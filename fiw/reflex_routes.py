"""What a trained model with the organ actually does, question by question.

    python -m fiw.reflex_routes --seed 2

For each operation: which token it feeds to each of the organ's inputs (a, b, or
something else), which of the organ's results it reads, split by whether the two
operands have the same sign bit, and how often that route is right.
"""
import argparse
from collections import Counter

import numpy as np
import torch

from fiw import reflex
from fiw.organ import OPS

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=2)
ap.add_argument("--steps", type=int, default=3000)
args = ap.parse_args()
torch.manual_seed(args.seed)
rng = np.random.default_rng(args.seed)
model = reflex.WithOrgan(expect=True).to(reflex.DEVICE)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=args.steps, pct_start=0.1)
for step in range(args.steps):
    loss = model.loss(reflex.to_torch(reflex.questions(512, rng)), 1.0)
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
model.eval()
test = np.random.default_rng(99)
for i, name in enumerate(OPS):
    q = reflex.questions(4000, test, i)
    batch = reflex.to_torch(q)
    got, (looked, picked) = model.answer(batch)
    got, looked, picked = got.cpu().numpy(), looked.cpu().numpy(), picked.cpu().numpy()
    role = lambda pos: np.where(pos == q["where_a"], "a", np.where(pos == q["where_b"], "b", "other"))
    rows = np.arange(len(got))
    a, b = q["value"][rows, q["where_a"]], q["value"][rows, q["where_b"]]
    sign = np.where((a >> 15) == (b >> 15), "same sign", "signs differ")
    routes = Counter(zip(sign, role(looked[:, 0]), role(looked[:, 1]), [OPS[p] for p in picked], got == q["answer"]))
    print(f"{name}: right {np.mean(got == q['answer']):.3f}")
    for (sg, fin, fn, op, ok), count in sorted(routes.items(), key=lambda kv: -kv[1])[:6]:
        print(f"    {count:5d}  {sg:12}  IN={fin:5} N={fn:5}  reads {op:4}  {'right' if ok else 'WRONG'}")
