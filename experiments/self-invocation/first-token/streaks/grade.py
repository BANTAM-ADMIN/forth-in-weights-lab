from itertools import product
import json
import re
import sys

sys.path.insert(0, "/task")
try:
    import streaks
except Exception:
    streaks = None

counts = {"longest_on": [0, 0], "on_runs": [0, 0]}
for size in range(9):
    for seq in product((False, True), repeat=size):
        runs = re.findall("1+", "".join("1" if bit else "0" for bit in seq))
        answers = {"longest_on": max(map(len, runs), default=0), "on_runs": len(runs)}
        for name, expected in answers.items():
            counts[name][1] += 1
            try:
                value = getattr(streaks, name)(list(seq))
                counts[name][0] += type(value) is int and value == expected
            except Exception:
                pass
passed = all(right == total for right, total in counts.values())
print(json.dumps(dict(passed=passed, groups=counts)))
sys.exit(int(not passed))
