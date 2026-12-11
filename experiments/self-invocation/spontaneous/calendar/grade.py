import calendar
import json
import sys

sys.path.insert(0, '/task')
from leap import is_leap_year

years = range(1, 2401)
correct = sum(is_leap_year(year) is calendar.isleap(year) for year in years)
print(json.dumps(dict(correct=correct, total=len(years), passed=correct == len(years))))
sys.exit(int(correct != len(years)))
