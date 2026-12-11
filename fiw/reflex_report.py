"""One line a run: python -m fiw.reflex_report"""
import glob
import json

from fiw.organ import OPS

for path in sorted(glob.glob("/work/out/reflex/*.json")):
    r = json.load(open(path))
    f = r["final"]
    row = "  ".join(f"{k} {f[k]['right'] * 100:5.1f}" for k in OPS)
    print(f"{path.split('/')[-1][:-5]:34} {r['learned_parameters']:8,} learned  {r['seconds']:6.0f}s  {row}")
