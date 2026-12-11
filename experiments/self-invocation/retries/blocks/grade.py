"""Grade the final file independently of the worker and the public examples."""
import json
import sys
sys.path.insert(0, '/task')
import blocks as module

total = correct = 0

def check(actual, expected):
    global total, correct
    total += 1
    correct += type(actual) is int and actual == expected

for size in range(1, 26):
    for count in range(200):
        capacity = next(total for total in range(0, count + size + 1, size) if total >= count)
        check(module.blocks_needed(count, size), len(range(0, capacity, size)))
        check(module.padding_needed(count, size), capacity-count)
print(json.dumps(dict(passed=total == correct, correct=correct, total=total)))
sys.exit(int(total != correct))
