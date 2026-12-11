"""The composition test: two organ operations in a row, nothing written out between.
(docs/design-compose.md)

    python -m fiw.compose chain --seed 1 --steps 4000            # blind: cannot see the numbers
    python -m fiw.compose chain --seed 1 --steps 4000 --sighted
    python -m fiw.compose plain --seed 1 --steps 4000

A question is up to three numbers that do not matter, then one of

    Q ( a op1 b ) op2 c =          Q a op1 ( b op2 c ) =

The model makes six choices at the `=`: the two operands and the result for a first
organ operation, and the same for a second, whose operands may also be the first
result.  The first result reaches the second operation through the adapter
(fiw/organ.py), a fixed circuit that gives it its bits back.

Training sees final answers only.  Every route is tried on the organ and is right or
wrong; the loss is minus the log of the chance of taking a right one.
"""
import argparse
import json
import os
import time
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fiw import organ
from fiw.reflex import DEVICE, Reader, to_torch

OPS = organ.OPS
ORDERED = ("lt", "ult")
PAD, NUM, Q, EQ, LP, RP, OP0 = 0, 1, 2, 3, 4, 5, 6
KINDS = OP0 + len(OPS)
LENGTH = 12                                     # up to three numbers that do not matter, then nine tokens
SLOTS = 6                                       # the numbers in a question: up to three spare, then a, b, c
A, B, C, U = 3, 4, 5, SLOTS                     # U: the first operation's result, as an operand of the second
M = 1 << 16
HELD = set(np.random.default_rng(0).permutation(128)[:16].tolist())     # kinds of question never trained on
SEEN = [k for k in range(128) if k not in HELD]
LEFT = {"Q": 3, "(": 4, "a": 5, "op1": 6, "b": 7, ")": 8, "op2": 9, "c": 10}
RIGHT = {"Q": 3, "a": 4, "op1": 5, "(": 6, "b": 7, "op2": 8, "c": 9, ")": 10}


def questions(n: int, rng: np.random.Generator, kinds: list[int], group: int = 1) -> dict[str, np.ndarray]:
    """n questions of the given kinds (shape * 64 + op1 * 8 + op2), their answers, and what is where.

    With `group`, each run of that many questions is one question asked with different numbers."""
    combo = np.repeat(rng.choice(kinds, n // group), group)
    right, op1, op2 = combo >= 64, (combo // 8) % 8, combo % 8
    a, b, c = rng.integers(0, M, (3, n))
    small = rng.random(n) < 0.25
    a[small], b[small], c[small] = rng.integers(0, 300, (3, small.sum()))
    inner = np.where(right, op2, op1)
    same = (rng.random(n) < 0.5) & (inner == OPS.index("eq"))   # or `equal` would nearly always be false
    b[same & ~right], c[same & right] = a[same & ~right], b[same & right]

    def each(ops, x, nn_):
        out = np.zeros(n, dtype=np.int64)
        for i, name in enumerate(OPS):
            out[ops == i] = organ.truth(name, x[ops == i], nn_[ops == i])
        return out

    u = np.where(right, each(op2, c, b), each(op1, b, a))       # the bracket
    same = (rng.random(n) < 0.5) & (np.where(right, op1, op2) == OPS.index("eq"))
    c[same & ~right], a[same & right] = u[same & ~right], u[same & right]
    answer = np.where(right, each(op1, u, a), each(op2, c, u))

    kind = np.zeros((n, LENGTH), dtype=np.int64)
    value = np.zeros((n, LENGTH), dtype=np.int64)
    numpos = np.zeros((n, SLOTS), dtype=np.int64)
    used = np.zeros((n, SLOTS), dtype=bool)
    extra = np.repeat(rng.integers(0, 4, n // group), group)
    for k in range(3):                                          # spare numbers, just before Q
        on = extra > k
        kind[on, 2 - k], value[on, 2 - k] = NUM, rng.integers(0, M, on.sum())
        numpos[:, 2 - k], used[:, 2 - k] = 2 - k, on
    kind[:, LENGTH - 1] = EQ
    for is_right, lay in ((False, LEFT), (True, RIGHT)):
        rows = right == is_right
        kind[rows, lay["Q"]], kind[rows, lay["("]], kind[rows, lay[")"]] = Q, LP, RP
        kind[rows, lay["op1"]], kind[rows, lay["op2"]] = OP0 + op1[rows], OP0 + op2[rows]
        for slot, name, v in ((A, "a", a), (B, "b", b), (C, "c", c)):
            kind[rows, lay[name]], value[rows, lay[name]] = NUM, v[rows]
            numpos[rows, slot], used[rows, slot] = lay[name], True
    return {"kind": kind, "value": value, "numpos": numpos, "used": used, "answer": answer,
            "right_shape": right, "op1": op1, "op2": op2, "combo": combo}


class Frozen(nn.Module):
    """A compiled circuit held as it is: buffers, not parameters."""

    def __init__(self, compiled: dict):
        super().__init__()
        self.lanes, self.width, self.n = compiled["inputs"], compiled["width"], len(compiled["layers"])
        for i, (gate, up, down) in enumerate(compiled["layers"]):
            for name, m in (("gate", gate), ("up", up), ("down", down)):
                self.register_buffer(f"{name}{i}", torch.tensor(m))
        self.register_buffer("read", torch.tensor(compiled["read"]))

    def forward(self, feed: torch.Tensor) -> torch.Tensor:
        shape = feed.shape[:-1]
        feed = feed.reshape(-1, feed.shape[-1])
        r = torch.zeros(feed.shape[0], self.width, dtype=self.read.dtype, device=feed.device)
        r[:, 0] = 1.0                                           # the constant-one lane
        r[:, self.lanes] = feed.to(r.dtype)
        for i in range(self.n):
            gate, up, down = (getattr(self, f"{k}{i}") for k in ("gate", "up", "down"))
            r = r + (F.relu(r @ gate.T) * (r @ up.T)) @ down.T
        return (r @ self.read.T).reshape(*shape, -1)


class Chain(nn.Module):
    """Organ, adapter, organ.  Six choices are learned; nothing else is."""

    def __init__(self, width: int = 64, layers: int = 2, sighted: bool = False, group: int = 1):
        super().__init__()
        assert group == 1 or not sighted            # a sighted model may route each set of numbers differently
        self.sighted, self.width, self.group = sighted, width, group
        self.reader = Reader(width, layers, kinds=KINDS, length=LENGTH)
        self.look = nn.Linear(width, 4 * width)                 # at `=`: what each of four operand places looks for
        self.key = nn.Linear(width, width)
        self.inner = nn.Linear(width, 2)                        # the second operation taking the first's result
        self.pick = nn.Linear(width, 2 * len(OPS))
        self.organ, self.adapter = Frozen(organ.compile_organ()), Frozen(organ.compile_adapter())

    def choices(self, batch):
        """Scores for: first operation's IN and N over the numbers, the second's over the numbers and U, and the two results."""
        kind, value = batch["kind"], batch["value"]
        h = self.reader(kind, value if self.sighted else torch.zeros_like(value))
        want = self.look(h[:, -1]).view(-1, 4, self.width)
        score = want @ self.key(h).transpose(1, 2) / self.width ** 0.5              # (batch, 4, tokens)
        score = score.gather(2, batch["numpos"].unsqueeze(1).expand(-1, 4, -1))     # (batch, 4, SLOTS)
        score = score.masked_fill(~batch["used"].unsqueeze(1), -1e9)
        second = torch.cat([score[:, 2:], self.inner(h[:, -1]).unsqueeze(-1)], -1)  # (batch, 2, SLOTS + 1)
        pick = self.pick(h[:, -1]).view(-1, 2, len(OPS))
        return score[:, :2], second, pick[:, 0], pick[:, 1]

    def bundles(self, batch):
        v = batch["value"].gather(1, batch["numpos"])                               # (batch, SLOTS)
        bits = ((v.unsqueeze(-1) >> torch.arange(16, device=v.device)) & 1).double()
        return torch.cat([v.unsqueeze(-1).double(), bits], -1)                      # value and bits, by a fixed path

    def loss(self, batch):
        s1, s2, p1, p2 = self.choices(batch)
        g1, g2 = F.log_softmax(s1, -1).double(), F.log_softmax(s2, -1).double()
        w1, w2 = F.log_softmax(p1, -1).double(), F.log_softmax(p2, -1).double()
        b, S, K = s1.shape[0], SLOTS, len(OPS)
        want = batch["answer"]
        with torch.no_grad():
            x = self.bundles(batch)
            pair = lambda i, n: torch.cat(torch.broadcast_tensors(i, n), -1)
            first = self.organ(pair(x.view(b, S, 1, 17), x.view(b, 1, S, 17)))      # (b, IN, N, K)
            ok_direct = first.round() == want.view(b, 1, 1, 1)                      # a second step that ignores the first
            u = self.adapter(first.reshape(b, S * S * K, 1))                        # every first result, with its bits
            R = u.shape[1]
            ok_in = self.organ(pair(u.view(b, R, 1, 17), x.view(b, 1, S, 17))).round() == want.view(b, 1, 1, 1)
            ok_n = self.organ(pair(x.view(b, 1, S, 17), u.view(b, R, 1, 17))).round() == want.view(b, 1, 1, 1)
            ok_both = self.organ(pair(u, u)).round() == want.view(b, 1, 1)
        if self.group > 1:
            # The same question with several sets of numbers: a route counts only if it is right
            # for all of them.  A blind model's choices are the same across the group anyway.
            G = self.group
            g1, g2, w1, w2 = g1[::G], g2[::G], w1[::G], w2[::G]
            ok_direct, ok_in, ok_n, ok_both = (m.view(b // G, G, *m.shape[1:]).all(1) for m in (ok_direct, ok_in, ok_n, ok_both))
            b = b // G
        lp1 = (g1[:, 0].view(b, S, 1, 1) + g1[:, 1].view(b, 1, S, 1) + w1.view(b, 1, 1, K)).reshape(b, R)
        k2 = w2.view(b, 1, 1, K)
        parts = [
            (g2[:, 0, :S].view(b, S, 1, 1) + g2[:, 1, :S].view(b, 1, S, 1) + k2).masked_fill(~ok_direct, -1e9),
            (lp1.view(b, R, 1, 1) + g2[:, 0, S].view(b, 1, 1, 1) + g2[:, 1, :S].view(b, 1, S, 1) + k2).masked_fill(~ok_in, -1e9),
            (lp1.view(b, R, 1, 1) + g2[:, 1, S].view(b, 1, 1, 1) + g2[:, 0, :S].view(b, 1, S, 1) + k2).masked_fill(~ok_n, -1e9),
            (lp1.view(b, R, 1) + (g2[:, 0, S] + g2[:, 1, S]).view(b, 1, 1) + w2.view(b, 1, K)).masked_fill(~ok_both, -1e9),
        ]
        return -torch.logsumexp(torch.cat([p.flatten(1) for p in parts], 1), -1).mean()

    @torch.no_grad()
    def answer(self, batch):
        """Six choices, made once with no answer in sight; then organ, adapter, organ."""
        s1, s2, p1, p2 = self.choices(batch)
        route = torch.stack([s1[:, 0].argmax(-1), s1[:, 1].argmax(-1), p1.argmax(-1),
                             s2[:, 0].argmax(-1), s2[:, 1].argmax(-1), p2.argmax(-1)], 1)
        x, rows = self.bundles(batch), torch.arange(s1.shape[0], device=s1.device)
        first = self.organ(torch.cat([x[rows, route[:, 0]], x[rows, route[:, 1]]], -1))[rows, route[:, 2]]
        both = torch.cat([x, self.adapter(first.unsqueeze(-1)).unsqueeze(1)], 1)    # the numbers, and U
        y = self.organ(torch.cat([both[rows, route[:, 3]], both[rows, route[:, 4]]], -1))[rows, route[:, 5]]
        return y.round().long(), route


class Plain(nn.Module):
    """No organ: the answer has to come out of the learned weights, as 16 bits."""

    def __init__(self, width: int = 128, layers: int = 4):
        super().__init__()
        self.reader, self.out = Reader(width, layers, kinds=KINDS, length=LENGTH), nn.Linear(width, 16)

    def loss(self, batch):
        want = ((batch["answer"].unsqueeze(-1) >> torch.arange(16, device=DEVICE)) & 1).float()
        return F.binary_cross_entropy_with_logits(self.out(self.reader(batch["kind"], batch["value"])[:, -1]), want)

    @torch.no_grad()
    def answer(self, batch):
        bits = (self.out(self.reader(batch["kind"], batch["value"])[:, -1]) > 0).long()
        return (bits << torch.arange(16, device=DEVICE)).sum(-1), None


def meant(q: dict, route: np.ndarray) -> np.ndarray:
    """Did it take the route the question spells out (operands either way round where that is the same thing)?"""
    right = q["right_shape"]
    inner, outer = np.where(right, q["op2"], q["op1"]), np.where(right, q["op1"], q["op2"])
    free = lambda ops: ~np.isin(ops, [OPS.index(k) for k in ORDERED])

    def step(i, n, op, want_i, want_n, want_op):
        straight = (i == want_i) & (n == want_n)
        return (op == want_op) & (straight | (free(want_op) & (i == want_n) & (n == want_i)))

    one = step(route[:, 0], route[:, 1], route[:, 2], np.where(right, C, B), np.where(right, B, A), inner)
    two = step(route[:, 3], route[:, 4], route[:, 5], np.where(right, U, C), np.where(right, A, U), outer)
    return one & two


@torch.no_grad()
def measure(model, kinds: list[int], n: int = 4000, seed: int = 10_001, routes: Counter | None = None) -> dict:
    model.eval()
    q = questions(n, np.random.default_rng(seed), kinds)
    got, route = model.answer(to_torch(q))
    ok = got.cpu().numpy() == q["answer"]
    mul = (q["op1"] == OPS.index("mul")) | (q["op2"] == OPS.index("mul"))
    out = {"right": float(ok.mean()), "right_with_multiply": float(ok[mul].mean())}
    by_kind = {int(k): {"right": float(ok[q["combo"] == k].mean())} for k in np.unique(q["combo"])}
    if route is not None:
        route = route.cpu().numpy()
        as_meant = meant(q, route)
        out["uses_first_result"] = float(((route[:, 3] == U) | (route[:, 4] == U)).mean())
        out["as_spelled_out"] = float(as_meant.mean())
        out["right_another_way"] = float((ok & ~as_meant).mean())
        for k in by_kind:
            by_kind[k]["as_spelled_out"] = float(as_meant[q["combo"] == k].mean())
        if routes is not None:
            name = lambda s: {A: "a", B: "b", C: "c", U: "U"}.get(int(s), "spare")
            for i in np.flatnonzero(~as_meant):
                shape = "a.(b.c)" if q["right_shape"][i] else "(a.b).c"
                r = route[i]
                routes[(shape, OPS[q["op1"][i]], OPS[q["op2"][i]],
                        f"{name(r[1])} {OPS[r[2]]} {name(r[0])}", f"{name(r[4])} {OPS[r[5]]} {name(r[3])}", bool(ok[i]))] += 1
    model.train()
    if n >= 20_000:
        out["by_kind"] = by_kind
    return out


def train(which: str, seed: int, steps: int, batch_size: int, lr: float, sighted: bool, every: int,
          width: int, layers: int, group: int = 1) -> dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = (Chain(sighted=sighted, group=group) if which == "chain" else Plain(width, layers)).to(DEVICE)
    learned = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    curve, start = [], time.time()
    for step in range(1, steps + 1):
        loss = model.loss(to_torch(questions(batch_size, rng, SEEN, group)))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % every == 0 or step == steps:
            s, h = measure(model, SEEN, 2000), measure(model, sorted(HELD), 2000)
            curve.append({"step": step, "loss": float(loss), "seen": s, "held": h})
            print(f"{which} seed {seed} step {step:6d} {time.time() - start:6.0f}s loss {float(loss):8.4f}  "
                  f"trained kinds {s['right']:.3f}  held-out kinds {h['right']:.3f}"
                  + (f"  as spelled out {s['as_spelled_out']:.3f}" if "as_spelled_out" in s else ""), flush=True)
    routes = Counter()
    final = {"seen": measure(model, SEEN, 20_000, 20_002, routes), "held": measure(model, sorted(HELD), 20_000, 20_003, routes)}
    other = [{"shape": k[0], "op1": k[1], "op2": k[2], "first": k[3], "second": k[4], "right": k[5], "count": c}
             for k, c in routes.most_common(25)]
    return {"model": which, "sighted": sighted, "group": group, "seed": seed, "steps": steps, "learned_parameters": learned,
            "seconds": round(time.time() - start, 1), "final": final, "other_routes": other, "curve": curve}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["chain", "plain"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--every", type=int, default=250)
    ap.add_argument("--sighted", action="store_true")
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--tag", default="")
    ap.add_argument("--group", type=int, default=1)
    args = ap.parse_args()
    result = train(args.which, args.seed, args.steps, args.batch, args.lr, args.sighted, args.every, args.width, args.layers, args.group)
    result["device"] = str(DEVICE)
    os.makedirs("/work/out/compose", exist_ok=True)
    kind = args.which + ("-sighted" if args.sighted else "-blind" if args.which == "chain" else "") + (f"-group{args.group}" if args.group > 1 else "")
    with open(f"/work/out/compose/{kind}{args.tag}-seed{args.seed}-steps{args.steps}.json", "w") as f:
        json.dump(result, f, indent=1)
    print(json.dumps({k: v for k, v in result.items() if k != "curve"}, indent=1))
