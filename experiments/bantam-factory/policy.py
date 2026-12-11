"""Assemble the ROMs and name their tokens. Only llama.cpp executes these words."""
import json
import sys
from pathlib import Path

import machine as vm

tokenizer = json.loads(Path(sys.argv[1]).read_text())
vocab = tokenizer['model']['vocab']
added = {token['content']: token['id'] for token in tokenizer['added_tokens']}


def compile_word(source):
    image = vm.assemble(source)
    return dict(source=source, rom=vm.header(image, [0]).removesuffix(vm.event_token(0)),
                length=len(image) + 1)


# The low/high literals encode the type of the latest actual tool receipt:
# reset=00, read=01, changed file=10, verifier exit=11. flag is the exit status
# (one for pass). Before the final OR the stack is the two-bit dispatch result.
routes = [compile_word(f'flag @ {1 - (tag & 1)} or {tag >> 1} and {tag & 1} or')
          for tag in range(4)]
guards = [compile_word(f'flag @ {bit} and') for bit in (0, 1)]
print(json.dumps(dict(special_ids=[t['id'] for t in tokenizer['added_tokens'] if t['special']], routes=routes, guards=guards, handoff=compile_word('flag @'),
                      controls=[vocab['Action'], vocab['ĠTEST'], vocab['ĠCLOSE'], added['<|im_end|>']], events=[vm.event_token(0), vm.event_token(1)],
                      states={str(added[vm.state_token(state)]): vm.state_token(state)
                              for state in vm.STATES}, run=vocab['Ġrun'], done=vocab['Ġdone'])))
