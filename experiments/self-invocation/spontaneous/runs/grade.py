from itertools import groupby, product
import json
import sys

sys.path.insert(0, '/task')
from runs import collapse_runs

total = correct = 0
for size in range(6):
    for chars in product("ab ê", repeat=size):
        text = "".join(chars)
        expected = "".join(char for char, _ in groupby(text))
        total += 1
        correct += collapse_runs(text) == expected
print(json.dumps(dict(correct=correct, total=total, passed=correct == total)))
sys.exit(int(correct != total))
