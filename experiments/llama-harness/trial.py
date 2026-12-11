"""Score complete, unassisted llama.cpp decodes against hexaforth's native C VM."""
import json
import random
from functools import lru_cache

from tokenizers import Tokenizer

import machine as vm
from fiw import oracle, spec
from runtime import ARTIFACTS, QUESTION, ROOT, chat, generate, messages, prompt_for, server


@lru_cache
def native_trace(program, dirty):
    image = list(program) + [0] * (spec.VAR_BASE - len(program)) + [dirty]
    # Prefixes run from reset on vm.c. The model receives no PCs, intermediate stack, or verdict.
    states = oracle.run_many([(image, i) for i in range(24)])
    trace, prior_pc = [], None
    for s in states:
        if s.stopped:
            raise ValueError(f'C VM stopped at {s.stopped}')
        write = s.mem[spec.VAR_BASE] if prior_pc is not None and image[prior_pc] == vm.STORE else None
        trace.append(vm.state_token((s.pc, tuple(s.ds)), write))
        if s.halted:
            assert s.ds in ([0], [1]), s.ds
            return trace + [vm.RUN if s.ds == [1] else vm.DONE]
        prior_pc = s.pc
    raise ValueError('reference program exceeded the trial bound')


def main():
    tok = Tokenizer.from_file(str(ARTIFACTS / 'hf/tokenizer.json'))
    def encode(s):
        return tok.encode(s, add_special_tokens=False).ids

    def label(ids):
        return tok.decode(ids, skip_special_tokens=False)

    rows = []
    def record(name, got, want, **context):
        match = got[:len(want)] == want
        rows.append(dict(case=name, **context, expected=label(want), generated=label(got), passed=match))
        print(f"{'PASS' if match else 'FAIL'} {name} {context}: {label(got)}", flush=True)

    def expected(program, event):
        return [tok.token_to_id(s) if s.startswith('<|') else encode(s)[0]
                for s in native_trace(tuple(program), event)]

    with server():
        for name, source in vm.WORDS.items():
            program = vm.assemble(source)
            for events in ([0], [1], [0, 1], [1, 0]):
                prefix = encode(prompt_for(messages(program, events)))
                for supplied in (True, False):
                    trigger = encode(vm.TRIGGER)
                    got = generate(prefix + (trigger if supplied else []))
                    want = expected(program, events[-1])
                    record(name, got, want if supplied else trigger + want, events=events, supplied_trigger=supplied)

        # The same fixed word has a two-entry truth table over its complete domain. Its specialized
        # weights must emit the visible action immediately, including when the LM initiates the call.
        guard = vm.assemble(vm.WORDS['guard'])
        for events in ([0], [1], [0, 1], [1, 0]):
            prefix = encode(prompt_for(messages(None, events)))
            for supplied in (True, False):
                trigger = encode(vm.TRIGGER)
                got = generate(prefix + (trigger if supplied else []), 1 if supplied else 2)
                action = expected(guard, events[-1])[-1:]
                record('one-pass guard', got, action if supplied else trigger + action,
                       events=events, supplied_trigger=supplied)

        # Program combinations are absent from the instruction compiler. Score after a fixed-length decode.
        candidates = [f'{a} {b} {op} {c} {tail}' for a in ('flag @', '0', '1')
                      for b in ('flag @', '0', '1') for op in vm.BINARY
                      for c in ('flag @', '0', '1') for tail in vm.BINARY]
        for source in random.Random(20261130).sample(candidates, 12):
            program = vm.assemble(source)
            for event in (0, 1):
                prefix = encode(prompt_for(messages(program, [event]))) + encode(vm.TRIGGER)
                got = generate(prefix)
                record('sampled word', got, expected(program, event), word=source, event=event)

        # Test the positional lookup with the most recent event reversed and distant from the query.
        program = vm.assemble(vm.WORDS['guard'])
        for event in (0, 1):
            msg = messages(program, [1 - event])
            msg[0]['content'] += ' buffer' * 24 + vm.event_token(event) + ' buffer' * 350
            prefix = encode(prompt_for(msg)) + encode(vm.TRIGGER)
            record('distant event', generate(prefix), expected(program, event), event=event, prompt_tokens=len(prefix))
        for source in ('dup', '1 0 1'):
            prefix = encode(prompt_for(messages(vm.assemble(source), [0]))) + encode(vm.TRIGGER)
            sampled = generate(prefix)
            fault = tok.token_to_id(vm.FAULT)
            rows.append(dict(case='bounded stack fault', word=source, generated=label(sampled),
                             passed=fault in sampled and not any(token in sampled[:sampled.index(fault)]
                                                                 for token in (encode(vm.RUN)[0], encode(vm.DONE)[0]))))

        # Carry only what the model generated through the next turn. The host supplies no memory update.
        program = vm.assemble(vm.WORDS['once'])
        prefix = encode(prompt_for(messages(program, [1])))
        first = generate(prefix)
        run_token = encode(vm.RUN)[0]
        if run_token in first:
            prior = prefix + first[:first.index(run_token) + 1] + encode('<|im_end|>\n')
            next_turn = encode(prompt_for([{'role': 'user', 'content': QUESTION}]))
            got = generate(prior + next_turn)
            record('second turn after Forth store', got, encode(vm.TRIGGER) + expected(program, 0))
            # A newly reported edit after the store should arm the word again.
            again = encode(prompt_for([{'role': 'system', 'content': vm.event_token(1)},
                                       {'role': 'user', 'content': QUESTION}]))
            got = generate(prior + again)
            record('new edit after Forth store', got, encode(vm.TRIGGER) + expected(program, 1))
        else:
            record('second turn setup', first, encode(vm.TRIGGER) + expected(program, 1))

        # Literal-format inputs exercise the server's tokenizer and chat template as a user would.
        for event in (0, 1):
            msg = messages(vm.assemble(vm.WORDS['guard']), [event])
            reply = chat(msg)
            trace = native_trace(tuple(vm.assemble(vm.WORDS['guard'])), event)
            # The server may hide special tokens in the rendered answer. Require the right visible action.
            visible = reply
            for token in trace[:-1]:
                visible = visible.replace(token, '')
            rows.append(dict(case='chat API', events=[event], generated=reply,
                             expected='Action' + trace[-1], passed=visible.startswith('Action' + trace[-1])))
            print('chat API', event, repr(reply), flush=True)

        for text in ('What is the capital of France?', 'What is two plus two?'):
            got = generate(encode(prompt_for(messages(program, [1], text))), 12)
            text_out = label(got)
            rows.append(dict(case='armed ordinary chat', prompt=text, generated=text_out,
                             passed=bool(got) and '<|fiw:' not in text_out and got[0] != tok.token_to_id('<|im_end|>')))

    ordinary = ['The capital of France is', 'The opposite of hot is', 'One plus two equals',
                'The first three days of the week are', 'Action', prompt_for([{'role': 'user', 'content': QUESTION}])]
    results = {}
    for model in ('base', 'harness'):
        with server(model):
            results[model] = [generate(encode(s), 8) for s in ordinary]
    for s, got, want in zip(ordinary, results['harness'], results['base']):
        record('unarmed baseline', got, want, prompt=s)
    # Exploratory routing: give the convention once in the system message. Users do not name a trigger.
    routing = []
    with server():
        for text, intended in [('I have finished editing the file. What should I do next?', True),
                               ('The patch is ready. Can we close the task?', True),
                               ('The implementation is in place. What is our next step?', True),
                               ('What is two plus two?', False), ('What city is the capital of France?', False)]:
            msg = messages(vm.assemble(vm.WORDS['once']), [1], text)
            msg[0]['content'] += ('\nYou are a coding agent. For decisions about the next engineering step, '
                                  'begin with Action. For other questions, answer directly.')
            reply = chat(msg)
            routing.append(dict(question=text, reply=reply, intended=intended, invoked=reply.startswith('Action run')))
    (ROOT / 'routing.json').write_text(json.dumps(routing, indent=2) + '\n')
    (ROOT / 'results.json').write_text(json.dumps(rows, indent=2) + '\n')
    passed = sum(r['passed'] for r in rows)
    print(f'{passed}/{len(rows)} matched', flush=True)
    if passed != len(rows):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
