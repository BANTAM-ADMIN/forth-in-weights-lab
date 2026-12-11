"""Which kinds of two-step question a trained model gets right, and how.   python -m fiw.compose_report FILE"""
import json
import sys

from fiw.organ import OPS

d = json.load(open(sys.argv[1]))
for part in ("seen", "held"):
    f = d["final"][part]
    print(f"{part}: " + "  ".join(f"{k} {v:.3f}" for k, v in f.items() if k != "by_kind"))
    kinds = {int(k): v for k, v in f["by_kind"].items()}
    good = [k for k, v in kinds.items() if v.get("as_spelled_out", v["right"]) > 0.99]
    print(f"  {len(good)} of {len(kinds)} kinds done as spelled out (or right, for the plain model) over 99% of the time")
    for k, v in sorted(kinds.items()):
        if k not in good:
            shape = "a {} (b {} c)" if k >= 64 else "(a {} b) {} c"
            print(f"    {shape.format(OPS[(k // 8) % 8], OPS[k % 8]):24} right {v['right']:.3f}"
                  + (f"  as spelled out {v['as_spelled_out']:.3f}" if "as_spelled_out" in v else ""))
