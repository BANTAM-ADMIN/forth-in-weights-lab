"""Score recorded GGUF state and halt tokens after inference with hexaforth's native vm.c."""
import json
import sys
from pathlib import Path

from trial import native_trace
from machine import assemble

counts = dict(calls=0, tokens=0, live_calls=0, live_tokens=0)
live = False
for line in Path(sys.argv[1]).read_text().splitlines():
    row = json.loads(line)
    if row['kind'] in ('preflight', 'run_start'):
        live = True
    if row['kind'] != 'decision':
        continue
    got = row['trace'] + [row['token']]
    expected = native_trace(tuple(assemble(row['word'])), row['receipts'][-1])
    if got != expected:
        raise ValueError(f"{row['stage']}: expected {expected}, generated {got}")
    counts['calls'] += 1
    counts['tokens'] += len(got)
    if live:
        counts['live_calls'] += 1
        counts['live_tokens'] += len(got)
if not counts['live_calls']:
    raise ValueError('no live controller calls in transcript')
print(json.dumps(counts))
