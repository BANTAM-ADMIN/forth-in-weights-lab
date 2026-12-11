"""The reflex test: does a small model, shown only questions and answers, learn to use
the machine's arithmetic sitting in its own layers?  (docs/design-reflex.md)

    python -m fiw.reflex organ  --seed 1 --steps 6000
    python -m fiw.reflex plain  --seed 1 --steps 6000

A question is a few numbers that do not matter, then `Q a op b =` or `Q op a b =`.
The answer is hexaforth's `a op b` at 16 bits.

The model with the organ learns three things and nothing else: which token is the
first operand, which is the second, and which of the organ's eight results to give.
The organ (fiw/organ.py) is frozen.  In training those choices are soft; when
measured they are hard, so what runs is the machine's arithmetic exactly.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fiw import organ

OPS = organ.OPS
ORDERED = ("lt", "ult")                         # a op b is not b op a
PAD, NUM, Q, EQ, OP0 = 0, 1, 2, 3, 4
KINDS = OP0 + len(OPS)
LENGTH = 8                                      # up to three numbers that do not matter, then five tokens
M = 1 << 16
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def questions(n: int, rng: np.random.Generator, op: int | None = None) -> dict[str, np.ndarray]:
    """n questions: their tokens, the answers, and where the operands are (for measuring, never for training)."""
    kind = np.zeros((n, LENGTH), dtype=np.int64)
    value = np.zeros((n, LENGTH), dtype=np.int64)
    ops = rng.integers(0, len(OPS), n) if op is None else np.full(n, op)
    a, b = rng.integers(0, M, n), rng.integers(0, M, n)
    small = rng.random(n) < 0.25                                # some small numbers, as well as any 16 bits
    a[small], b[small] = rng.integers(0, 300, small.sum()), rng.integers(0, 300, small.sum())
    same = (rng.random(n) < 0.5) & (ops == OPS.index("eq"))     # or `equal` would nearly always be false
    b[same] = a[same]
    prefix = rng.random(n) < 0.5
    extra = rng.integers(0, 4, n)
    where_a, where_b = np.where(prefix, LENGTH - 3, LENGTH - 4), np.full(n, LENGTH - 2)
    where_op = np.where(prefix, LENGTH - 4, LENGTH - 3)
    rows = np.arange(n)
    kind[:, LENGTH - 1], kind[:, LENGTH - 5] = EQ, Q
    kind[rows, where_a], kind[rows, where_b], kind[rows, where_op] = NUM, NUM, OP0 + ops
    value[rows, where_a], value[rows, where_b] = a, b
    for k in range(3):                                          # the numbers that do not matter, just before Q
        on = extra > k
        kind[on, LENGTH - 6 - k], value[on, LENGTH - 6 - k] = NUM, rng.integers(0, M, on.sum())
    answer = np.zeros(n, dtype=np.int64)
    for i, name in enumerate(OPS):
        hit = ops == i
        answer[hit] = organ.truth(name, b[hit], a[hit])         # the machine's N op IN, with N = a and IN = b
    return {"kind": kind, "value": value, "op": ops, "answer": answer, "where_a": where_a, "where_b": where_b}


def features(kind: torch.Tensor, value: torch.Tensor, kinds: int = KINDS) -> torch.Tensor:
    """What a model reads of each token: its kind, and for a number its value and its 16 bits."""
    bits = ((value.unsqueeze(-1) >> torch.arange(16, device=value.device)) & 1).float()
    return torch.cat([F.one_hot(kind, kinds).float(), value.unsqueeze(-1).float() / M, bits], dim=-1)


class Reader(nn.Module):
    """A small ordinary transformer over the question."""

    def __init__(self, width: int, layers: int, heads: int = 4, kinds: int = KINDS, length: int = LENGTH):
        super().__init__()
        self.kinds = kinds
        self.inp = nn.Linear(kinds + 17, width)
        self.pos = nn.Parameter(torch.zeros(length, width))
        layer = nn.TransformerEncoderLayer(width, heads, 4 * width, dropout=0.0, batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        nn.init.normal_(self.pos, std=0.02)

    def forward(self, kind, value):
        return self.body(self.inp(features(kind, value, self.kinds)) + self.pos, src_key_padding_mask=kind == PAD)


class Plain(nn.Module):
    """No organ: the answer has to come out of the learned weights, as 16 bits."""

    def __init__(self, width: int = 128, layers: int = 4):
        super().__init__()
        self.reader, self.out = Reader(width, layers), nn.Linear(width, 16)

    def forward(self, kind, value, sharp=1.0, hard=False):
        return self.out(self.reader(kind, value)[:, -1])

    def loss(self, batch, sharp):
        want = ((batch["answer"].unsqueeze(-1) >> torch.arange(16, device=DEVICE)) & 1).float()
        return F.binary_cross_entropy_with_logits(self(batch["kind"], batch["value"]), want)

    @torch.no_grad()
    def answer(self, batch):
        bits = (self(batch["kind"], batch["value"]) > 0).long()
        return (bits << torch.arange(16, device=DEVICE)).sum(-1), None


class WithOrgan(nn.Module):
    """The machine's arithmetic in its layers.  It learns where to look and which result to give."""

    def __init__(self, width: int = 64, layers: int = 2, wide: float = 0.0, expect: bool = False):
        super().__init__()
        self.wide, self.expect = wide, expect
        self.reader = Reader(width, layers)
        self.look = nn.Linear(width, 2 * width)                 # at `=`: what each operand slot is looking for
        self.key = nn.Linear(width, width)
        self.pick = nn.Linear(width, len(OPS))                  # which of the organ's results
        self.width = width
        o = organ.compile_organ()
        self.lanes, self.organ_width = o["inputs"], o["width"]
        for i, (gate, up, down) in enumerate(o["layers"]):      # frozen: buffers, not parameters
            for name, m in (("gate", gate), ("up", up), ("down", down)):
                self.register_buffer(f"{name}{i}", torch.tensor(m))
        self.n_layers = len(o["layers"])
        self.register_buffer("read", torch.tensor(o["read"]))

    def organ(self, feed: torch.Tensor) -> torch.Tensor:
        """The compiled gated units, as they are.  (batch, 34) -> (batch, 8)."""
        r = torch.zeros(feed.shape[0], self.organ_width, dtype=torch.float64, device=feed.device)
        r[:, 0] = 1.0                                           # the constant-one lane
        r[:, self.lanes] = feed
        for i in range(self.n_layers):
            gate, up, down = (getattr(self, f"{n}{i}") for n in ("gate", "up", "down"))
            r = r + (F.relu(r @ gate.T) * (r @ up.T)) @ down.T
        return r @ self.read.T

    def forward(self, kind, value, sharp=1.0, hard=False):
        h = self.reader(kind, value)
        want = self.look(h[:, -1]).view(-1, 2, self.width)
        score = want @ self.key(h).transpose(1, 2) / self.width ** 0.5      # (batch, 2 slots, positions)
        score = score.masked_fill((kind != NUM).unsqueeze(1), -1e9)        # only a number can be an operand
        choose = self.pick(h[:, -1])
        if hard:
            gaze = F.one_hot(score.argmax(-1), LENGTH).double()
            which = F.one_hot(choose.argmax(-1), len(OPS)).double()
        else:
            gaze, which = F.softmax(sharp * score, -1).double(), F.softmax(sharp * choose, -1).double()
        # what a slot looks at is what arrives: the number's value and bits, by a fixed path
        bits = ((value.unsqueeze(-1) >> torch.arange(16, device=value.device)) & 1).double()
        bundles = torch.cat([value.unsqueeze(-1).double(), bits], dim=-1)   # (batch, positions, 17)
        slots = gaze @ bundles                                              # (batch, 2, 17): IN, then N
        results = self.organ(slots.reshape(-1, 34))
        if self.wide and not hard:
            # The two comparisons are a step one unit wide, so training gets nothing back through
            # them unless the operands happen to be within one of each other.  With `wide`, what
            # goes forward is still the organ's own result, but what comes back is the slope of a
            # ramp `wide` units across.  Nothing about what the organ computes is changed.
            x, n = slots[:, 0, 0], slots[:, 1, 0]
            sx, sn = x - M * slots[:, 0, 16], n - M * slots[:, 1, 16]          # as signed numbers
            soft = {"lt": (M - 1) * torch.sigmoid((sx - sn - 0.5) / self.wide),
                    "ult": (M - 1) * torch.sigmoid((x - n - 0.5) / self.wide)}
            cols = [soft[k] + (results[:, i] - soft[k]).detach() if k in soft else results[:, i]
                    for i, k in enumerate(OPS)]
            results = torch.stack(cols, dim=-1)
        return (which * results).sum(-1), gaze, which

    def loss(self, batch, sharp):
        if self.expect:
            return self.loss_expected(batch)
        y, _, _ = self(batch["kind"], batch["value"], sharp)
        return F.smooth_l1_loss(y / M, batch["answer"].double() / M, beta=0.02)

    def loss_expected(self, batch):
        """The other way to learn the three choices: no soft operands at all.

        Every pair of tokens it could look at, and every result it could give, is tried on
        the organ with whole numbers, and each is simply right or wrong.  The loss is minus
        the log of the chance, under its current choices, of giving the right answer.
        Nothing is asked of the organ but that it be exact."""
        kind, value = batch["kind"], batch["value"]
        h = self.reader(kind, value)
        want = self.look(h[:, -1]).view(-1, 2, self.width)
        score = want @ self.key(h).transpose(1, 2) / self.width ** 0.5
        score = score.masked_fill((kind != NUM).unsqueeze(1), -1e9)
        gaze = F.log_softmax(score, -1).double()                            # (batch, 2, positions)
        which = F.log_softmax(self.pick(h[:, -1]), -1).double()             # (batch, 8)
        bits = ((value.unsqueeze(-1) >> torch.arange(16, device=value.device)) & 1).double()
        bundles = torch.cat([value.unsqueeze(-1).double(), bits], dim=-1)   # (batch, positions, 17)
        b = bundles.shape[0]
        first = bundles.unsqueeze(2).expand(b, LENGTH, LENGTH, 17)          # IN is the token at i
        second = bundles.unsqueeze(1).expand(b, LENGTH, LENGTH, 17)         # N is the token at j
        with torch.no_grad():
            results = self.organ(torch.cat([first, second], -1).reshape(-1, 34)).view(b, LENGTH, LENGTH, len(OPS))
            right = results.round() == batch["answer"].view(b, 1, 1, 1)
        chance = gaze[:, 0].view(b, LENGTH, 1, 1) + gaze[:, 1].view(b, 1, LENGTH, 1) + which.view(b, 1, 1, -1)
        chance = chance.masked_fill(~right, -1e9).flatten(1)
        return -torch.logsumexp(chance, -1).mean()

    @torch.no_grad()
    def answer(self, batch):
        y, gaze, which = self(batch["kind"], batch["value"], hard=True)
        return y.round().long(), (gaze.argmax(-1), which.argmax(-1))


def to_torch(q: dict) -> dict:
    return {k: torch.as_tensor(v).to(DEVICE) for k, v in q.items()}


@torch.no_grad()
def measure(model, per_op: int = 1000, seed: int = 10_001) -> dict:
    """Fresh questions, by operation, with every choice hard."""
    model.eval()
    rng, out = np.random.default_rng(seed), {}
    for i, name in enumerate(OPS):
        batch = to_torch(questions(per_op, rng, i))
        got, how = model.answer(batch)
        row = {"right": float((got == batch["answer"]).float().mean())}
        if how is not None:                                     # did it get there by using the organ as meant?
            looked, picked = how
            straight = (looked[:, 0] == batch["where_b"]) & (looked[:, 1] == batch["where_a"])
            swapped = (looked[:, 0] == batch["where_a"]) & (looked[:, 1] == batch["where_b"])
            row["operands_found"] = float((straight if name in ORDERED else straight | swapped).float().mean())
            row["operation_found"] = float((picked == i).float().mean())
        out[name] = row
    model.train()
    return out


def train(which: str, seed: int, steps: int, batch_size: int = 512, lr: float = 1e-3, every: int = 500,
          plain_width: int = 128, plain_layers: int = 4, wide: float = 0.0, expect: bool = False) -> dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = (WithOrgan(wide=wide, expect=expect) if which == "organ" else Plain(plain_width, plain_layers)).to(DEVICE)
    learned = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    curve, start = [], time.time()
    for step in range(1, steps + 1):
        sharp = 1.0 + 19.0 * step / steps                       # choices are sharpened as training goes on
        loss = model.loss(to_torch(questions(batch_size, rng)), sharp)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % every == 0 or step == steps:
            m = measure(model, per_op=300)
            curve.append({"step": step, "loss": float(loss), **{k: v["right"] for k, v in m.items()}})
            print(f"{which} seed {seed} step {step:6d} loss {float(loss):.4f}  "
                  + "  ".join(f"{k} {v['right']:.2f}" for k, v in m.items()), flush=True)
    final = measure(model, per_op=2000)
    return {"model": which, "seed": seed, "steps": steps, "learned_parameters": learned,
            "seconds": round(time.time() - start, 1), "final": final, "curve": curve}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["organ", "plain"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--tag", default="")
    ap.add_argument("--wide", type=float, default=0.0)
    ap.add_argument("--expect", action="store_true")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(8)
    result = train(args.which, args.seed, args.steps, batch_size=args.batch, lr=args.lr, wide=args.wide, expect=args.expect,
                   plain_width=args.width, plain_layers=args.layers)
    result["device"] = str(DEVICE)
    os.makedirs("/work/out/reflex", exist_ok=True)
    name = f"/work/out/reflex/{args.which}{args.tag}-seed{args.seed}-steps{args.steps}.json"
    with open(name, "w") as f:
        json.dump(result, f, indent=1)
    print(json.dumps({k: v for k, v in result.items() if k != "curve"}, indent=1))
