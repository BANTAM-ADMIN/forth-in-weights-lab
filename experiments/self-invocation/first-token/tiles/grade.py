import itertools
import json
import sys

sys.path.insert(0, "/task")
try:
    import tiles
except Exception:
    tiles = None

counts = {"offset": [0, 0], "position": [0, 0]}
for width in range(1, 17):
    for index, pair in enumerate(itertools.product(range(12), range(width))):
        try:
            flat = tiles.offset(*pair, width)
            counts["offset"][0] += type(flat) is int and flat == index
        except Exception:
            pass
        try:
            coords = tiles.position(index, width)
            counts["position"][0] += type(coords) is tuple and coords == pair
        except Exception:
            pass
        for group in counts.values():
            group[1] += 1
passed = all(right == total for right, total in counts.values())
print(json.dumps(dict(passed=passed, groups=counts)))
sys.exit(int(not passed))
