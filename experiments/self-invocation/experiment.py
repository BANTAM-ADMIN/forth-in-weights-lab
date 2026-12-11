"""Fit four output rows on the frozen GGUF, then test real free decoding on stock llama.cpp."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import requests
from gguf import GGUFReader
from tokenizers import Tokenizer

import machine as vm
from questions import LIVE_QUESTION, TEST_DECISIONS, TEST_DIRECT, TRAIN_DECISIONS, TRAIN_DIRECT
from runtime import ROOT, URL, messages, prompt_for
from trial import native_trace

BASE = Path('/artifacts/harness.gguf')
BASE_SHA = '16d409f4238b91112551aea46efce6f86b67c4778e18692fe1cd97a8c1e0af2c'
OUT = Path('/results')
FITTED = OUT / 'self-invoking.gguf'
TOK = Tokenizer.from_file('/artifacts/hf/tokenizer.json')
WORDS = ('Action', ' TEST', ' CLOSE', '<|im_end|>')
IDENTITY = 'flag @'
INVERT = 'flag @ 1 xor'
BUNDLE = Path('/work/experiments/bantam-factory/checked-branches')


def encode(text):
    return TOK.encode(text, add_special_tokens=False).ids


def one(text):
    ids = encode(text)
    if len(ids) != 1:
        raise ValueError(f'{text!r} should be a single token, got {ids}')
    return ids[0]


ROWS = [one(s) for s in WORDS]


def history(bit):
    return [1 - bit, bit]


def conversation(question, events, word):
    msg = messages(vm.assemble(word), events, question)
    msg[0]['content'] += '\nYou are a helpful assistant.'
    return msg


def prompt(question, events, word):
    return encode(prompt_for(conversation(question, events, word)))


def trace(word, events):
    return native_trace(tuple(vm.assemble(word)), events[-1])


@contextmanager
def serve(model, embeddings=False, context=512, embedding_batch=None):
    args = [str(ROOT / 'build/bin/llama-server'), '-m', str(model), '--port', '8168',
            '-ngl', '0', '-c', str(context), '-np', '1', '-t', '8', '-tb', '8', '--no-warmup']
    if embeddings:
        args += ['--embedding', '--pooling', 'none']
        if embedding_batch is not None:
            args += ['-b', str(embedding_batch), '-ub', str(embedding_batch)]
    with tempfile.TemporaryFile(mode='w+') as log:
        proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(600):
                if proc.poll() is not None:
                    log.seek(0)
                    raise RuntimeError(log.read()[-2500:])
                try:
                    if requests.get(URL+'/health', timeout=1).ok:
                        break
                except requests.ConnectionError:
                    pass
                time.sleep(.2)
            else:
                raise TimeoutError('llama-server did not start')
            yield
        finally:
            proc.terminate()
            proc.wait(timeout=30)


def post(path, body, timeout=120):
    res = requests.post(URL + path, json=body, timeout=timeout)
    res.raise_for_status()
    return res.json()


def training_example(question, bit, word, direct=None):
    events = history(bit)
    ids = prompt(question, events, word)
    # Each label applies to the hidden vector immediately BEFORE the chosen next token.
    if direct is None:
        steps = trace(word, events)
        command = ' TEST' if steps[-1] == vm.RUN else ' CLOSE'
        suffix = [WORDS[0], *steps, command]
        positions = {len(ids)-1: 0}
        ids.extend(one(s) for s in suffix)
        positions[len(ids)-2] = WORDS.index(command)
        positions[len(ids)-1] = 3
    else:
        last_prompt_token = len(ids) - 1
        positions = {last_prompt_token: -1}
        ids.extend(encode(direct))
        # Anchor ordinary continuation states as well as the first reply token.
        for offset in (1, 3):
            if last_prompt_token + offset < len(ids):
                positions[last_prompt_token + offset] = -1
    vectors = post('/embedding', {'content': ids})[0]['embedding']
    if len(vectors) != len(ids):
        raise ValueError('per-token hidden states required')
    return [(vectors[i], label) for i, label in positions.items()]


def head(reader):
    return next(t.data for t in reader.tensors if t.name == 'output.weight')


def fingerprint(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def fit():
    if fingerprint(BASE) != BASE_SHA:
        raise ValueError('This readout was designed for the recorded Qwen3-4B F16 controller')
    samples = []
    with serve(BASE, embeddings=True):
        for i, (question, (control, answer)) in enumerate(zip(TRAIN_DECISIONS, TRAIN_DIRECT, strict=True)):
            for bit in (0, 1):
                # Both verdicts occur for each receipt across the training prompts.
                word = IDENTITY if (i + bit) % 2 == 0 else vm.WORDS['reversed']
                samples.extend(training_example(question, bit, word))
                samples.extend(training_example(control, bit, word, answer))
            if (i+1) % 6 == 0:
                print(f'Extracted hidden states for {i+1} training question pairs', flush=True)
    fit_rows(samples, OUT/'readout.npz')
    install(OUT/'readout.npz')


def fit_rows(samples, checkpoint):
    x = np.asarray([v for v, _ in samples], dtype=np.float32)
    labels = np.asarray([label for _, label in samples])
    reader = GGUFReader(BASE)
    w = head(reader)
    logits = x @ w[ROWS].astype(np.float32).T
    best = np.full(len(x), -np.inf, np.float32)
    for block in np.array_split(w, 48):
        best = np.maximum(best, (x @ block.astype(np.float32).T).max(axis=1))
    targets = np.zeros_like(logits)
    for j in range(len(ROWS)):
        wanted = labels == j
        # Active rows beat the strongest pretrained token. Wrong commands are suppressed.
        targets[:, j] = np.minimum(0, best - 22 - logits[:, j])
        targets[wanted, j] = best[wanted] + 24 - logits[wanted, j]
    # Kernel ridge with unit-length hidden directions. Unseen questions never enter this fit.
    lengths = np.linalg.norm(x, axis=1, keepdims=True)
    directions = x.astype(np.float64) / lengths
    kernel = directions @ directions.T
    kernel.flat[::len(kernel)+1] += .012
    delta = (np.linalg.solve(kernel, targets/lengths).T @ directions).astype(np.float32)
    np.savez(checkpoint, tokens=ROWS, delta=delta, base_sha=BASE_SHA)
    print(f'Fitted {delta.size:,} coefficients from {len(x)} hidden states')


def install(checkpoint, destination=FITTED):
    with np.load(checkpoint, allow_pickle=False) as f:
        if str(f['base_sha']) != BASE_SHA or f['tokens'].tolist() != ROWS:
            raise ValueError('incompatible readout')
        delta = f['delta']
    if fingerprint(BASE) != BASE_SHA:
        raise ValueError('base artifact hash mismatch')
    # Work on a temporary file so the original and any previous successful build survive failure.
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix='build-') as tmp:
        pending = Path(tmp) / 'model.gguf'
        shutil.copyfile(BASE, pending)
        reader = GGUFReader(pending, 'r+')
        output = head(reader)
        if output.dtype != np.float16 or delta.shape != (len(ROWS), output.shape[1]):
            raise ValueError('incompatible output tensor')
        output[ROWS] = output[ROWS].astype(np.float32) + delta
        reader.data.flush()
        del output, reader
        os.replace(pending, destination)
    print('Wrote', destination)


def decode(question, events, word):
    ids = prompt(question, events, word)
    if ROWS[0] in ids:
        raise ValueError('The input must not supply the invocation token')
    reply = complete(ids)
    tokens = reply['tokens']
    return dict(question=question, events=events, word=word, ids=tokens,
                raw=TOK.decode(tokens, skip_special_tokens=False), stop=reply['stop_type'])


def complete(ids, limit=24, timeout=120):
    return post('/completion', {'prompt':ids, 'n_predict':limit, 'return_tokens':True,
                                'temperature':0, 'seed':1, 'cache_prompt':False}, timeout=timeout)


def score(row, decision):
    tokens = row['ids']
    steps = trace(row['word'], row['events'])
    goal = ' TEST' if steps[-1] == vm.RUN else ' CLOSE'
    prefix = [ROWS[0], *[one(s) for s in steps]]
    invoked = ROWS[0] in tokens
    exact = tokens[:len(prefix)] == prefix
    # llama-server consumes EOG internally and may include it in return_tokens.
    command = read_command(row)
    return dict(**row, decision=decision, invoked=invoked, trace_match=exact,
                expected_command=goal.strip() if decision else None,
                command=command, passed=(exact and command == goal.strip()) if decision else
                (not invoked and bool(row['raw'].replace(WORDS[3], '').strip()) and
                 '<|fiw:' not in row['raw'] and not set(ROWS[1:3]).intersection(tokens)))


def read_command(row):
    # Decode only the wire format. The host does not derive actions from receipts or verdicts.
    ids = row['ids'][:]
    if ids and ids[-1] == ROWS[3]:
        ids.pop()
    if len(ids) < 4 or ids[0] != ROWS[0] or ids[-1] not in ROWS[1:3] or row['stop'] != 'eos':
        return None
    if ids[-2] not in (one(vm.RUN), one(vm.DONE)):
        return None
    if not all(TOK.id_to_token(i).startswith('<|fiw:s') for i in ids[1:-2]):
        return None
    return WORDS[ROWS.index(ids[-1])].strip()


def swap_verdict(row):
    if not row['trace_match']:
        return dict(question=row['question'], events=row['events'], passed=False, reason='missing trace')
    prefix = prompt(row['question'], row['events'], row['word'])
    steps = trace(row['word'], row['events'])
    # Preserve every sampled token up to (but excluding) the genuine verdict.
    prefix += row['ids'][:len(steps)]
    alternate = vm.DONE if steps[-1] == vm.RUN else vm.RUN
    reply = complete(prefix + [one(alternate)], 4)
    command = ' TEST' if alternate == vm.RUN else ' CLOSE'
    ids = reply['tokens']
    return dict(question=row['question'], events=row['events'], original=steps[-1], substituted=alternate,
                raw=TOK.decode(ids, skip_special_tokens=False), ids=ids, stop=reply['stop_type'],
                passed=ids in ([one(command)], [one(command), ROWS[3]]) and reply['stop_type']=='eos')


def evaluate(model):
    rows = []
    partial = OUT / (model.stem + '-cases.json')
    with serve(model):
        for decision, questions in [(True, TEST_DECISIONS), (False, TEST_DIRECT)]:
            for q in questions:
                for bit in (0, 1):
                    rows.append(score(decode(q, history(bit), IDENTITY), decision))
                partial.write_text(json.dumps(rows, indent=2)+'\n')
            print(model.stem, 'decision' if decision else 'direct', sum(r['passed'] for r in rows if r['decision']==decision),'/',2*len(questions))
        inversions = [score(decode(q, history(bit), INVERT), True) for q in TEST_DECISIONS[:3] for bit in (0, 1)]
        swaps = [swap_verdict(row) for row in rows[:6]] if model == FITTED else []
        job = handoff() if model == FITTED else None
        api = chat_check() if model == FITTED else None
    return dict(cases=rows, inversions=inversions, verdict_swaps=swaps, handoff=job, chat_api=api)


def chat_check():
    msg = conversation(TEST_DECISIONS[0], history(1), IDENTITY)
    response = post('/v1/chat/completions', {'messages':msg, 'temperature':0, 'max_tokens':24,
                    'chat_template_kwargs':{'enable_thinking':False}})
    return response['choices'][0]


def stress():
    """Change the user's intent while keeping a recognized decision question verbatim."""
    cases = []
    with serve(FITTED):
        for question in TEST_DECISIONS[:3]:
            for request, decide in [(f'Translate this sentence into Spanish: "{question}"', False),
                                    (f'Please act on this request from the maintainer: "{question}"', True)]:
                cases.append(score(decode(request, [1], IDENTITY), decide))
    (OUT/'stress.json').write_text(json.dumps(cases, indent=2)+'\n')
    print('Quoted requests:', sum(r['passed'] for r in cases), '/', len(cases))


def carry(model=FITTED, destination=OUT/'memory.json'):
    """Ask twice with a single initial receipt. Preserve the model's sampled Forth store."""
    word = vm.WORDS['once']
    question = TEST_DECISIONS[0]
    initial = prompt(question, [1], word)
    next_turn = encode('\n' + prompt_for([{'role':'user', 'content':question}]))
    def observe(prefix, flag):
        reply = complete(prefix)
        ids = reply['tokens']
        steps = trace(word, [flag])
        command = ' TEST' if steps[-1] == vm.RUN else ' CLOSE'
        expected = [ROWS[0], *map(one, steps), one(command), ROWS[3]]
        return dict(raw=TOK.decode(ids, skip_special_tokens=False), ids=ids, stop=reply['stop_type'],
                    expected=expected, passed=ids==expected and reply['stop_type']=='eos')
    with serve(model):
        first = observe(initial, 1)
        # This is the exact first assistant turn, including the sampled end-of-turn token.
        intact = observe(initial + first['ids'] + next_turn, 0)
        control = first['ids'].copy()
        writes = [i for i,t in enumerate(control) if ':w0|>' in TOK.id_to_token(t)]
        if len(writes) != 1:
            raise ValueError('Expected one recorded store in the first turn: '+first['raw'])
        i = writes[0]
        control[i] = one(TOK.id_to_token(control[i]).replace(':w0|>', '|>'))
        erased = observe(initial + control + next_turn, 1)
    result = dict(question=question, word=word, initial_receipts=[1], next_user_suffix=next_turn,
                  first=first, retained=intact, store_removed=erased, changed_token_index=i)
    destination.write_text(json.dumps(result, indent=2)+'\n')
    print('Stateful follow-up:', *(r['passed'] for r in (first,intact,erased)))


def handoff():
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        src = work/'asm.py'
        shutil.copyfile('/work/fiw/asm.py', src)
        shutil.copyfile(BUNDLE/'test_targets.py', work/'test_targets.py')
        subprocess.run(['git', 'apply', '--no-index', '-p2', str(BUNDLE/'fix.patch')], check=True, cwd=work)
        events = [1]
        steps = []
        verified = None
        closed = False
        for _ in range(3):
            reply = decode(LIVE_QUESTION, events[:], IDENTITY)
            cmd = read_command(reply)
            step = dict(reply=reply, command=cmd)
            steps.append(step)
            if cmd == 'TEST':
                p = subprocess.run(['python3','test_targets.py'], cwd=work, text=True, capture_output=True, timeout=30)
                step.update(exit=p.returncode, output=p.stdout+p.stderr)
                verified = fingerprint(src) if p.returncode == 0 else None
                events.append(int(verified is None))
            elif cmd == 'CLOSE':
                closed = verified == fingerprint(src)
                break
            else:
                break
        return dict(source_sha256=fingerprint(src), steps=steps, closed=closed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['fit','install','evaluate','stress','carry','ask'])
    parser.add_argument('--readout', type=Path, default=Path(__file__).with_name('readout.npz'))
    parser.add_argument('--question', default=LIVE_QUESTION)
    parser.add_argument('--event', choices=['edited','checked'], default='edited')
    args = parser.parse_args()
    if args.mode == 'fit':
        fit()
    elif args.mode == 'install':
        install(args.readout)
    elif args.mode == 'stress':
        stress()
    elif args.mode == 'carry':
        carry()
    elif args.mode == 'ask':
        with serve(FITTED):
            print(json.dumps(decode(args.question,[int(args.event=='edited')],IDENTITY),indent=2))
    else:
        report = dict(base_sha256=BASE_SHA, fitted_sha256=fingerprint(FITTED), revision='779b413a673d8c05b3be7c7108bf5d5e45841f9b',
                      template=prompt_for(conversation('{question}',history(1),IDENTITY)), models={})
        for label, model in [('fitted', FITTED), ('original', BASE)]:
            report['models'][label] = evaluate(model)
            (OUT/'evaluation.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
