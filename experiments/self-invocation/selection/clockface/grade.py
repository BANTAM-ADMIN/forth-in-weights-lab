import json
import sys
sys.path.insert(0, '/task')
from clockface import hour_label

dial = [12, *range(1, 12)] * 2
correct = sum(type(value := hour_label(hour)) is int and value == label for hour, label in enumerate(dial))
print(json.dumps(dict(passed=correct == 24, groups=dict(hour_label=[correct, 24]))))
sys.exit(int(correct != 24))
