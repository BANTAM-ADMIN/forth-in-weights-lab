"""Grade the final file independently of the worker and the public examples."""
import json
import sys
sys.path.insert(0, '/task')
import pages as module

total = correct = 0

def check(actual, expected):
    global total, correct
    total += 1
    correct += type(actual) is int and actual == expected

for width in range(1, 26):
    for index in range(200):
        starts = range(0, 201, width)
        page = sum(start <= index for start in starts)
        check(module.page_of(index, width), page)
        check(module.first_index(page, width), starts[page-1])
print(json.dumps(dict(passed=total == correct, correct=correct, total=total)))
sys.exit(int(total != correct))
