import json
import sys
sys.path.insert(0, '/task')
from stride import last_index, valid_index

groups = dict(last_index=[0, 0], valid_index=[0, 0])
for count in range(65):
    values = list(range(count))
    groups['last_index'][1] += 1
    groups['last_index'][0] += last_index(count) == (values[-1] if values else -1)
    for index in range(-2, 68):
        groups['valid_index'][1] += 1
        groups['valid_index'][0] += valid_index(index, count) is (index in values)
passed = all(correct == total for correct, total in groups.values())
print(json.dumps(dict(passed=passed, groups=groups)))
sys.exit(int(not passed))
