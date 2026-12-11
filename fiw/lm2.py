"""Two operations asked in English, chosen by a language model that sees no numbers.

    python -m fiw.lm2 --seed 1

"Multiply 37 by 144, then add 9 to the result."  Qwen3-0.6B sees "#" for every number
(fiw/lm.py, blind) and makes six choices: two numbers and a result for the first
operation, and the same for the second, where an operand may be the first result.
Then organ, adapter, organ, in float32.  Trained on answers only: each wording comes
with several sets of numbers, and a route counts only if it is right on all of them.
"""
import argparse
import json
import os
import re
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fiw import lm, organ
from fiw.compose import Frozen
from fiw.compose3 import alu
from fiw.reflex import DEVICE

OPS, K, M = organ.OPS, len(organ.OPS), 1 << 16
SLOTS = 5                                       # a, b, c and up to two numbers that do not matter
U = SLOTS                                       # the first result, as an operand of the second operation
EITHER = [o in lm.EITHER for o in OPS]

# First operation, on {a} and {b}: the text, and whether {a} is N in "N op IN".
FIRST = {
    "add": [("add {a} and {b}", True), ("take {a} plus {b}", True), ("sum {a} and {b}", True)],
    "and": [("take the bitwise AND of {a} and {b}", True), ("AND {a} with {b}", True), ("compute {a} & {b}", True)],
    "or": [("take the bitwise OR of {a} and {b}", True), ("OR {a} with {b}", True), ("compute {a} | {b}", True)],
    "xor": [("take the bitwise XOR of {a} and {b}", True), ("XOR {a} with {b}", True), ("compute {a} ^ {b}", True)],
    "mul": [("multiply {a} by {b}", True), ("take {a} times {b}", True), ("find the product of {a} and {b}", True)],
    "eq": [("check whether {a} equals {b}", True), ("test if {a} and {b} are the same", True), ("compute {a} == {b}", True)],
}
# Second operation, on the first result and {c}: the text, and whether the result is N.
SECOND = {
    "add": [("add {c} to the result", True), ("add the result to {c}", True)],
    "and": [("AND the result with {c}", True), ("take the bitwise AND of {c} and the result", True)],
    "or": [("OR the result with {c}", True), ("take the bitwise OR of {c} and the result", True)],
    "xor": [("XOR the result with {c}", True), ("take the bitwise XOR of {c} and the result", True)],
    "mul": [("multiply the result by {c}", True), ("multiply {c} by the result", True)],
    "eq": [("check whether the result equals {c}", True), ("test if {c} and the result are the same", True)],
}
for _word, _op in (("signed", "lt"), ("unsigned", "ult")):
    FIRST[_op] = [(f"check whether {{a}} is less than {{b}} as {_word} numbers", True),
                  (f"check whether {{a}} is greater than {{b}} as {_word} numbers", False),
                  (f"compute the {_word} comparison {{a}} < {{b}}", True)]
    SECOND[_op] = [(f"check whether the result is less than {{c}} as {_word} numbers", True),
                   (f"check whether the result is greater than {{c}} as {_word} numbers", False),
                   (f"check whether {{c}} is less than the result as {_word} numbers", False)]
FRAMES = ["{F}, then {s}.", "{F}. Then {s}.", "{F} and after that {s}.", "First {f}; next {s}."]
HELD_FRAME = "Once you {f}, {s}."
BEFORE = lm.BESIDE[False][0]
HELD_PAIRS = {(int(p) // K, int(p) % K) for p in np.random.default_rng(0).permutation(K * K)[:8]}
SEEN_PAIRS = [(i, j) for i in range(K) for j in range(K) if (i, j) not in HELD_PAIRS]


def questions(n: int, rng: np.random.Generator, held_pairs: bool = False, held_frame: bool = False, group: int = 8) -> dict:
    """n wordings, each with `group` sets of numbers.  The text shows the first set."""
    pairs = sorted(HELD_PAIRS) if held_pairs else SEEN_PAIRS
    out = {k: np.zeros(n, dtype=np.int64) for k in ("op1", "op2", "a", "b", "c")}
    out.update(a_is_n=np.zeros(n, dtype=bool), result_is_n=np.zeros(n, dtype=bool), text=[],
               nums=np.zeros((n, group, SLOTS), dtype=np.int64), used=np.zeros((n, SLOTS), dtype=bool),
               answer=np.zeros((n, group), dtype=np.int64))
    for i in range(n):
        o1, o2 = pairs[rng.integers(len(pairs))]
        (f, a_is_n), (s, result_is_n) = (t[rng.integers(len(t))] for t in (FIRST[OPS[o1]], SECOND[OPS[o2]]))
        frame = HELD_FRAME if held_frame else FRAMES[rng.integers(len(FRAMES))]
        t = (BEFORE[rng.integers(len(BEFORE))] if rng.random() < 0.4 else "") + frame.format(F=f[0].upper() + f[1:], f=f, s=s)
        order = re.findall(r"\{(\w)\}", t)
        v = rng.integers(0, M, (group, len(order)))
        how = rng.random(group)
        v[how < 0.3] = rng.integers(0, 4, (int((how < 0.3).sum()), len(order)))
        v[(how >= 0.3) & (how < 0.5)] = rng.integers(0, 300, (int(((how >= 0.3) & (how < 0.5)).sum()), len(order)))
        ia, ib, ic = (order.index(x) for x in "abc")
        if o1 == OPS.index("eq"):
            same = rng.random(group) < 0.5
            v[same, ib] = v[same, ia]
        u = organ.truth(OPS[o1], *((v[:, ib], v[:, ia]) if a_is_n else (v[:, ia], v[:, ib])))
        if o2 == OPS.index("eq"):
            same = rng.random(group) < 0.5
            v[same, ic] = u[same]
        out["answer"][i] = organ.truth(OPS[o2], *((v[:, ic], u) if result_is_n else (u, v[:, ic])))
        out["nums"][i, :, :len(order)], out["used"][i, :len(order)] = v, True
        out["text"].append(t.format(**{x: int(v[0, j]) for j, x in enumerate(order)}) + "\nAnswer:")
        for key, val in (("op1", o1), ("op2", o2), ("a", ia), ("b", ib), ("c", ic), ("a_is_n", a_is_n), ("result_is_n", result_is_n)):
            out[key][i] = val
    return out


def spelled_out(q: dict) -> np.ndarray:
    """The route each wording spells out: IN, N, result for the first operation, then for the second."""
    in1, n1 = np.where(q["a_is_n"], q["b"], q["a"]), np.where(q["a_is_n"], q["a"], q["b"])
    in2, n2 = np.where(q["result_is_n"], q["c"], U), np.where(q["result_is_n"], U, q["c"])
    return np.stack([in1, n1, q["op1"], in2, n2, q["op2"]], 1)


def with_numbers(feats: dict, q: dict) -> dict:
    return {**feats, "nums": torch.as_tensor(q["nums"]).to(DEVICE), "answer": torch.as_tensor(q["answer"]).to(DEVICE)}


class Head2(nn.Module):
    """Six choices from the language model's hidden states.  It never computes, and here it never sees a number."""

    def __init__(self, width: int = 256, size: int = 1024):
        super().__init__()
        self.width = width
        d = len(lm.LAYERS) * size
        self.norm = nn.LayerNorm(size)
        self.ask = nn.Sequential(nn.Linear(d, width), nn.GELU(), nn.Linear(width, 4 * width + 2 + 2 * K))
        self.key = nn.Linear(d, width)
        self.organ, self.adapter = Frozen(organ.compile_organ()).float(), Frozen(organ.compile_adapter()).float()
        self.flat = 1.0

    def choices(self, batch):
        """Scores: first operation's IN and N over the numbers (b, 2, SLOTS); the second's over the numbers
        and the first result (b, 2, SLOTS + 1); and the two results (b, K) each."""
        e, keys = self.norm(batch["e"].float()).flatten(1), self.norm(batch["keys"].float()).flatten(2)
        a = self.ask(e)
        W = self.width
        s = a[:, :4 * W].view(-1, 4, W) @ self.key(keys).transpose(1, 2) / W ** 0.5
        s = s.masked_fill(~batch["used"].unsqueeze(1), -1e9)
        second = torch.cat([s[:, 2:], a[:, 4 * W:4 * W + 2].unsqueeze(-1)], -1)
        return s[:, :2], second, a[:, 4 * W + 2:4 * W + 2 + K], a[:, 4 * W + 2 + K:]

    def loss(self, batch):
        """Minus the log of the chance of a route that is right on every set of numbers."""
        s1, s2, p1, p2 = self.choices(batch)
        g1, g2, w1, w2 = (self.flat * F.log_softmax(t, -1).double() for t in (s1, s2, p1, p2))
        x, want = batch["nums"], batch["answer"]
        b, G, S = x.shape
        R = S * S * K
        with torch.no_grad():
            first = torch.stack(alu(x.view(b, G, 1, S), x.view(b, G, S, 1)), -1)            # (b, G, IN, N, K)
            u = first.reshape(b, G, R)
            ok_direct = (first == want.view(b, G, 1, 1, 1)).all(1)
            ok_in = (torch.stack(alu(x.view(b, G, 1, S), u.view(b, G, R, 1)), -1) == want.view(b, G, 1, 1, 1)).all(1)   # IN = U
            ok_n = (torch.stack(alu(u.view(b, G, R, 1), x.view(b, G, 1, S)), -1) == want.view(b, G, 1, 1, 1)).all(1)    # N = U
            ok_both = (torch.stack(alu(u, u), -1) == want.view(b, G, 1, 1)).all(1)
        lp1 = (g1[:, 0].view(b, S, 1, 1) + g1[:, 1].view(b, 1, S, 1) + w1.view(b, 1, 1, K)).reshape(b, R)
        k2 = w2.view(b, 1, 1, K)
        parts = [
            (g2[:, 0, :S].view(b, S, 1, 1) + g2[:, 1, :S].view(b, 1, S, 1) + k2).masked_fill(~ok_direct, -1e30),
            (lp1.view(b, R, 1, 1) + g2[:, 0, S].view(b, 1, 1, 1) + g2[:, 1, :S].view(b, 1, S, 1) + k2).masked_fill(~ok_in, -1e30),
            (lp1.view(b, R, 1, 1) + g2[:, 1, S].view(b, 1, 1, 1) + g2[:, 0, :S].view(b, 1, S, 1) + k2).masked_fill(~ok_n, -1e30),
            (lp1.view(b, R, 1) + (g2[:, 0, S] + g2[:, 1, S]).view(b, 1, 1) + w2.view(b, 1, K)).masked_fill(~ok_both, -1e30),
        ]
        return -torch.logsumexp(torch.cat([p.flatten(1) for p in parts], 1), -1).mean() / self.flat

    @torch.no_grad()
    def answer(self, batch, rounded: bool = True):
        """Six choices, made once; then organ, adapter, organ, in float32, on batch["value"]."""
        s1, s2, p1, p2 = self.choices(batch)
        route = torch.stack([s1[:, 0].argmax(-1), s1[:, 1].argmax(-1), p1.argmax(-1),
                             s2[:, 0].argmax(-1), s2[:, 1].argmax(-1), p2.argmax(-1)], 1)
        have = self.adapter(batch["value"].float().unsqueeze(-1))                           # (b, SLOTS, 17): value and bits
        rows = torch.arange(route.shape[0], device=route.device)
        first = self.organ(torch.cat([have[rows, route[:, 0]], have[rows, route[:, 1]]], -1))[rows, route[:, 2]]
        have = torch.cat([have, self.adapter(first.unsqueeze(-1)).unsqueeze(1)], 1)         # and the first result
        y = self.organ(torch.cat([have[rows, route[:, 3]], have[rows, route[:, 4]]], -1))[rows, route[:, 5]]
        return (y.round().long() if rounded else y), route


@torch.no_grad()
def measure(head: Head2, language: lm.Language, q: dict) -> dict:
    head.eval()
    batch = with_numbers(language.read(q["text"]), q)
    ok = []
    for g in range(q["nums"].shape[1]):
        got, route = head.answer({**batch, "value": batch["nums"][:, g]})
        ok.append(got.cpu().numpy() == q["answer"][:, g])
    head.train()
    ok, route, want = np.stack(ok, 1), route.cpu().numpy(), spelled_out(q)
    either = np.array(EITHER)
    step1 = (route[:, :2] == want[:, :2]).all(1) | (either[q["op1"]] & (route[:, :2] == want[:, 1::-1]).all(1))
    step2 = (route[:, 3:5] == want[:, 3:5]).all(1) | (either[q["op2"]] & (route[:, 3:5] == want[:, 4:2:-1]).all(1))
    spelled = step1 & step2 & (route[:, 2] == want[:, 2]) & (route[:, 5] == want[:, 5])
    pair = q["op1"] * K + q["op2"]
    return {"right": float(ok.mean()), "wordings_all_right": float(ok.all(1).mean()), "as_spelled_out": float(spelled.mean()),
            "uses_first_result": float(((route[:, 3] == U) | (route[:, 4] == U)).mean()),
            "pairs_of_operations": int(len(np.unique(pair))), "pairs_all_right": int(sum(ok[pair == p].all() for p in np.unique(pair)))}


def train(seed: int, steps: int, pool: int, batch: int, lr: float, every: int, flat: float, rank: int, group: int) -> dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    language = lm.Language(rank, blind=True, slots=SLOTS)
    tests = {"trained": questions(3000, rng, group=group), "held_pairs": questions(3000, rng, held_pairs=True, group=group),
             "held_frame": questions(3000, rng, held_frame=True, group=group)}
    q = questions(pool, rng, group=group)
    nums, answers = torch.as_tensor(q["nums"]).to(DEVICE), torch.as_tensor(q["answer"]).to(DEVICE)
    kept = None if rank else language.read(q["text"])
    head = Head2().to(DEVICE)
    learned = sum(p.numel() for p in head.parameters()) + sum(p.numel() for p in language.learned)
    opt = torch.optim.AdamW([{"params": head.parameters(), "lr": lr, "weight_decay": 0.01},
                             {"params": language.learned, "lr": lr / 5, "weight_decay": 0.0}])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [lr, lr / 5], total_steps=steps, pct_start=0.1)
    curve, start = [], time.time()
    for step in range(1, steps + 1):
        head.flat = min(1.0, flat + (1.0 - flat) * max(0.0, step / steps - 0.5) / 0.3)
        rows = torch.randint(0, pool, (batch,), device=DEVICE)
        feats = language.features([q["text"][i] for i in rows.tolist()]) if rank else {k: v[rows] for k, v in kept.items()}
        loss = head.loss({**feats, "nums": nums[rows], "answer": answers[rows]})
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(list(head.parameters()) + language.learned, 1.0)
        opt.step()
        sched.step()
        if step % every == 0 or step == steps:
            m = {name: measure(head, language, {k: v[:1000] for k, v in t.items()}) for name, t in tests.items()}
            curve.append({"step": step, "loss": float(loss), **{name: v["right"] for name, v in m.items()}})
            print(f"seed {seed} step {step:5d} {time.time() - start:4.0f}s loss {float(loss):8.4f}  trained {m['trained']['right']:.4f}  "
                  f"held-out pairs {m['held_pairs']['right']:.4f}  held-out frame {m['held_frame']['right']:.4f}  "
                  f"spelled out {m['trained']['as_spelled_out']:.3f}", flush=True)
    seconds = round(time.time() - start, 1)
    os.makedirs("/work/out/lm", exist_ok=True)
    torch.save({"head": head.state_dict(), "low_rank": [p.detach().cpu() for p in language.learned], "rank": rank, "blind": True},
               f"/work/out/lm/weights2-seed{seed}-rank{rank}.pt")
    return {"seed": seed, "steps": steps, "pool": pool, "flat": flat, "rank": rank, "group": group,
            "language_model_parameters": language.parameters, "learned_parameters": learned, "train_seconds": seconds,
            "final": {name: measure(head, language, t) for name, t in tests.items()}, "curve": curve}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--pool", type=int, default=20_000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--every", type=int, default=300)
    ap.add_argument("--flat", type=float, default=0.5)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--group", type=int, default=8)
    args = ap.parse_args()
    result = train(args.seed, args.steps, args.pool, args.batch, args.lr, args.every, args.flat, args.rank, args.group)
    with open(f"/work/out/lm/two-seed{args.seed}-steps{args.steps}-rank{args.rank}.json", "w") as f:
        json.dump(result, f, indent=1)
    print(json.dumps({k: v for k, v in result.items() if k != "curve"}, indent=1))
