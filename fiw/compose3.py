"""Three organ operations in a row, with the working routes found by search.

    python -m fiw.compose3 --seed 1 --steps 1500

A question is four numbers and three operations in one of the five ways of bracketing
them, after up to two numbers that do not matter:

    Q ( ( a . b ) . c ) . d =     Q a . ( b . ( c . d ) ) =     Q ( a . b ) . ( c . d ) =   ...

The model is blind (it sees what kind each token is, not the numbers) and makes nine
choices at the `=`: operands and result for each of three organ operations, where the
second may use the first result and the third the first two.  Then organ, adapter,
organ, adapter, organ.

Trying every route on the organ, as fiw/compose.py does, would be about 130 million
routes a question here.  So the routes are found by search, as a superoptimizer does
it: each question is asked with several sets of numbers, every candidate program is
run on all of them with whole-number arithmetic (which the organ has been checked to
equal), and a program is kept only if it is right on every set.  The loss is minus the
log of the chance the model gives to the programs kept.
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
from fiw.compose import Frozen
from fiw.reflex import DEVICE, Reader, to_torch

OPS = organ.OPS
K = len(OPS)
PAD, NUM, Q, EQ, LP, RP, OP0 = 0, 1, 2, 3, 4, 5, 6
KINDS = OP0 + K
SLOTS = 6                                       # up to two spare numbers, then a, b, c, d
A, B, C, D = 2, 3, 4, 5
U1, U2 = SLOTS, SLOTS + 1                       # earlier results, as operands
LENGTH = 15
M = 1 << 16
SHAPES = ["( ( a 1 b ) 2 c ) 3 d", "( a 1 ( b 2 c ) ) 3 d", "a 1 ( ( b 2 c ) 3 d )",
          "a 1 ( b 2 ( c 3 d ) )", "( a 1 b ) 2 ( c 3 d )"]
POSTFIX = ["a b 1 c 2 d 3", "a b c 2 1 d 3", "a b c 2 d 3 1", "a b c d 3 2 1", "a b 1 c d 3 2"]
N_KINDS = len(SHAPES) * K ** 3
HELD = set(np.random.default_rng(0).permutation(N_KINDS)[:N_KINDS // 10].tolist())
SEEN = [k for k in range(N_KINDS) if k not in HELD]
R1 = SLOTS * SLOTS * K                          # first steps: IN, N, result
C2 = 2 * SLOTS + 1                              # second steps that use U1: (U1, slot), (slot, U1), (U1, U1)
C3 = 2 * SLOTS + 3                              # third steps that use U2: with a slot, with U1 either way, with itself


def alu(n, x):
    """The machine's eight results for N op IN on whole numbers, as a list (fiw/organ.py `truth`)."""
    flag = lambda b: b.to(n.dtype) * (M - 1)
    s = lambda v: v - M * (v >> 15)
    return [(n + x) & (M - 1), n & x, n | x, n ^ x, (n * x) & (M - 1), flag(n == x), flag(s(n) < s(x)), flag(n < x)]


def value_of(shape: int, ops, a, b, c, d):
    """The question's answer, by a stack and its postfix form; numpy."""
    stack = []
    for t in POSTFIX[shape].split():
        if t in "abcd":
            stack.append({"a": a, "b": b, "c": c, "d": d}[t])
        else:
            x, n = stack.pop(), stack.pop()
            o = ops[int(t) - 1]
            out = np.zeros_like(n)
            for i, name in enumerate(OPS):
                out[o == i] = organ.truth(name, x[o == i], n[o == i])
            stack.append(out)
    return stack[0]


def questions(n: int, rng: np.random.Generator, kinds: list[int], group: int = 1) -> dict[str, np.ndarray]:
    """n questions; with `group`, each run of that many is one question with different numbers."""
    combo = np.repeat(rng.choice(kinds, n // group), group)
    shape, ops = combo // K ** 3, [(combo // 64) % 8, (combo // 8) % 8, combo % 8]
    nums = rng.integers(0, M, (4, n))
    how = rng.random(n)                                         # some tiny and some small, so comparisons go both ways
    nums[:, how < 0.3] = rng.integers(0, 4, (4, (how < 0.3).sum()))
    nums[:, (how >= 0.3) & (how < 0.5)] = rng.integers(0, 300, (4, ((how >= 0.3) & (how < 0.5)).sum()))
    extra = np.repeat(rng.integers(0, 3, n // group), group)
    kind, value = np.zeros((n, LENGTH), dtype=np.int64), np.zeros((n, LENGTH), dtype=np.int64)
    numpos, used = np.zeros((n, SLOTS), dtype=np.int64), np.zeros((n, SLOTS), dtype=bool)
    for k in range(2):
        on = extra > k
        kind[on, 1 - k], value[on, 1 - k] = NUM, rng.integers(0, M, on.sum())
        numpos[:, 1 - k], used[:, 1 - k] = 1 - k, on
    kind[:, 2], kind[:, LENGTH - 1] = Q, EQ
    answer = np.zeros(n, dtype=np.int64)
    for s, text in enumerate(SHAPES):
        rows = shape == s
        for p, t in enumerate(text.split(), start=3):
            if t in "abcd":
                slot = A + "abcd".index(t)
                kind[rows, p], value[rows, p] = NUM, nums[slot - A, rows]
                numpos[rows, slot], used[rows, slot] = p, True
            else:
                kind[rows, p] = LP if t == "(" else RP if t == ")" else OP0 + ops[int(t) - 1][rows]
        answer[rows] = value_of(s, [o[rows] for o in ops], *(nums[i, rows] for i in range(4)))
    return {"kind": kind, "value": value, "numpos": numpos, "used": used, "answer": answer,
            "shape": shape, "op1": ops[0], "op2": ops[1], "op3": ops[2], "combo": combo}


def spelled_out(q: dict) -> np.ndarray:
    """The route each question spells out, as nine choices (IN, N, result, three times).  For tests only."""
    o1, o2, o3 = q["op1"], q["op2"], q["op3"]
    table = [lambda: (B, A, o1, C, U1, o2, D, U2, o3), lambda: (C, B, o2, U1, A, o1, D, U2, o3),
             lambda: (C, B, o2, D, U1, o3, U2, A, o1), lambda: (D, C, o3, U1, B, o2, U2, A, o1),
             lambda: (B, A, o1, D, C, o3, U2, U1, o2)]
    out = np.zeros((len(o1), 9), dtype=np.int64)
    for s, f in enumerate(table):
        rows = q["shape"] == s
        out[rows] = np.stack([np.broadcast_to(v, o1.shape)[rows] for v in f()], 1)
    return out


@torch.no_grad()
def search_plain(x: torch.Tensor, want: torch.Tensor, chunk: int = 4) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Every three-step program right on all the sets of numbers, one at a time.  The check on `Chain3.loss`.

    x: (questions, sets, SLOTS) numbers; want: (questions, sets) answers.
    Returns the chains as rows (question, first, second-way, second-result, third-way, third-result),
    the pairs as rows (question, a first step, another first step, result) meaning result(N = second, IN = first),
    and counts."""
    nq, g, s = x.shape
    first = torch.stack(alu(x.view(nq, g, 1, s, 1).expand(nq, g, s, s, 1), x.view(nq, g, s, 1, 1).expand(nq, g, s, s, 1)), -1)
    first = first.reshape(nq, g, R1)                            # index: IN * SLOTS * K + N * K + result
    chains, pairs, tried = [], [], 0
    for lo in range(0, nq, chunk):
        u1, xs, t = first[lo:lo + chunk], x[lo:lo + chunk], want[lo:lo + chunk]
        n = u1.shape[0]
        e1, ex = u1.unsqueeze(-1), xs.unsqueeze(2).expand(n, g, R1, s)
        in2 = torch.cat([e1.expand(n, g, R1, s), ex, e1], -1)
        n2 = torch.cat([ex, e1.expand(n, g, R1, s), e1], -1)
        u2 = torch.stack(alu(n2, in2), -1).reshape(n, g, R1 * C2 * K)       # every second result that uses the first
        u1r = u1.unsqueeze(-1).expand(n, g, R1, C2 * K).reshape(n, g, -1)
        e2, ex = u2.unsqueeze(-1), xs.unsqueeze(2).expand(n, g, u2.shape[2], s)
        in3 = torch.cat([e2.expand(-1, -1, -1, s), ex, e2, u1r.unsqueeze(-1), e2], -1)
        n3 = torch.cat([ex, e2.expand(-1, -1, -1, s), u1r.unsqueeze(-1), e2, e2], -1)
        for k, res in enumerate(alu(n3, in3)):
            hit = (res == t.view(n, g, 1, 1)).all(1).nonzero()              # (question, second, third-way)
            r2 = hit[:, 1]
            chains.append(torch.stack([hit[:, 0] + lo, r2 // (C2 * K), (r2 // K) % C2, r2 % K, hit[:, 2],
                                       torch.full_like(r2, k)], 1))
        for k, res in enumerate(alu(u1.view(n, g, 1, R1), u1.view(n, g, R1, 1))):   # two first steps, then both
            hit = (res == t.view(n, g, 1, 1)).all(1).nonzero()
            pairs.append(torch.cat([hit[:, :1] + lo, hit[:, 1:], torch.full_like(hit[:, :1], k)], 1))
        tried += n * (R1 * C2 * K * C3 * K + R1 * R1 * K)
    return torch.cat(chains), torch.cat(pairs), {"programs_run": tried, "sets": g}


def merge(v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Group the columns of v (questions, sets, n) that agree on every set.

    Returns each column's group (questions, n) and the groups' values (questions, sets, most groups).
    Exact: columns are sorted on their values packed four to a 64-bit key, then neighbours compared."""
    nq, g, n = v.shape
    order = torch.arange(n, device=v.device).expand(nq, n)
    for lo in range(0, g, 4):
        key = torch.zeros(nq, n, dtype=torch.int64, device=v.device)
        for j in range(lo, min(lo + 4, g)):
            key = (key << 16) | v[:, j].long()
        order = order.gather(1, torch.sort(key.gather(1, order), dim=1, stable=True).indices)
    sv = v.gather(2, order.unsqueeze(1).expand(nq, g, n))
    rank = F.pad((sv[:, :, 1:] != sv[:, :, :-1]).any(1).long().cumsum(1), (1, 0))
    group = torch.empty_like(rank).scatter_(1, order, rank)
    values = torch.zeros(nq, g, int(rank.max()) + 1, dtype=v.dtype, device=v.device)
    return group, values.scatter_(2, group.unsqueeze(1).expand(nq, g, n), v)


def add_chances(lp: torch.Tensor, group: torch.Tensor, size: int) -> torch.Tensor:
    """Log of the summed chance of each group's members: lp, group (questions, n) -> (questions, size)."""
    top = torch.full((lp.shape[0], size), -1e30, dtype=lp.dtype, device=lp.device).scatter_reduce(1, group, lp.detach(), "amax")
    total = torch.zeros_like(top).scatter_add(1, group, torch.exp(lp - top.gather(1, group)))
    return top + torch.log(total.clamp_min(1e-300))


class Chain3(nn.Module):
    def __init__(self, width: int = 96, layers: int = 3, group: int = 8):
        super().__init__()
        self.width, self.group = width, group
        self.reader = Reader(width, layers, kinds=KINDS, length=LENGTH)
        self.look = nn.Linear(width, 6 * width)
        self.key = nn.Linear(width, width)
        self.inner = nn.Linear(width, 6)                        # U1 for step two's operands; U1, U2 for step three's
        self.pick = nn.Linear(width, 3 * K)
        self.organ, self.adapter = Frozen(organ.compile_organ()), Frozen(organ.compile_adapter())
        self.last = {}
        self.flat = 1.0         # below 1, working routes the model gives little chance to count for more (Guu et al. 2017)

    def choices(self, batch):
        """Scores: (b, 2, SLOTS), (b, 2, SLOTS + 1), (b, 2, SLOTS + 2) for the operands, and (b, 3, K)."""
        kind = batch["kind"]
        h = self.reader(kind, torch.zeros_like(batch["value"]))             # blind
        e = h[:, -1]
        score = self.look(e).view(-1, 6, self.width) @ self.key(h).transpose(1, 2) / self.width ** 0.5
        score = score.gather(2, batch["numpos"].unsqueeze(1).expand(-1, 6, -1))
        score = score.masked_fill(~batch["used"].unsqueeze(1), -1e9)
        inner = self.inner(e)
        s2 = torch.cat([score[:, 2:4], inner[:, 0:2].unsqueeze(-1)], -1)
        s3 = torch.cat([score[:, 4:6], inner[:, 2:4].unsqueeze(-1), inner[:, 4:6].unsqueeze(-1)], -1)
        return score[:, 0:2], s2, s3, self.pick(e).view(-1, 3, K)

    def numbers(self, batch):
        return batch["value"].gather(1, batch["numpos"])

    def loss(self, batch, chunk: int = 16):
        """Minus the log of the chance of a program that is right on every set of numbers.

        Results that agree on every set are merged and their chances added, after the first step
        and after the second, so each distinct result is carried forward once."""
        G, S = self.group, SLOTS
        nq = batch["kind"].shape[0] // G
        one = {k: v[::G] for k, v in batch.items()}                         # the choices are the same across a group
        s1, s2, s3, p = self.choices(one)
        g1, g2, g3, w = (self.flat * F.log_softmax(s, -1).double() for s in (s1, s2, s3, p))
        slots = lambda g, wk: (g[:, 0].view(nq, S, 1, 1) + g[:, 1].view(nq, 1, S, 1) + wk.view(nq, 1, 1, K)).reshape(nq, R1)
        way2 = torch.cat([g2[:, 0, S:S + 1] + g2[:, 1, :S], g2[:, 0, :S] + g2[:, 1, S:S + 1],
                          g2[:, 0, S:S + 1] + g2[:, 1, S:S + 1]], 1)                         # (nq, C2)
        u1, u2 = S, S + 1
        way3 = torch.cat([g3[:, 0, u2:u2 + 1] + g3[:, 1, :S], g3[:, 0, :S] + g3[:, 1, u2:u2 + 1],
                          g3[:, 0, u2:u2 + 1] + g3[:, 1, u2:u2 + 1]], 1)                     # (nq, 13): U2 with a slot or itself
        with torch.no_grad():
            x = self.numbers(batch).view(nq, G, S).int()
            want = batch["answer"].view(nq, G, 1, 1).int()
            first = torch.stack(alu(x.view(nq, G, 1, S, 1).expand(nq, G, S, S, 1), x.view(nq, G, S, 1, 1).expand(nq, G, S, S, 1)), -1)
            in1, v1 = merge(first.reshape(nq, G, R1))                       # index: IN * SLOTS * K + N * K + result
            n1 = v1.shape[2]
            e1, ex = v1.unsqueeze(-1), x.unsqueeze(2).expand(nq, G, n1, S)
            second = torch.stack(alu(torch.cat([ex, e1.expand(nq, G, n1, S), e1], -1),
                                     torch.cat([e1.expand(nq, G, n1, S), ex, e1], -1)), -1).reshape(nq, G, n1 * C2 * K)
            in2, v2 = merge(second)
            n2 = v2.shape[2]
        m1, m1_as_second = add_chances(slots(g1, w[:, 0]), in1, n1), add_chances(slots(g2[:, :, :S], w[:, 1]), in1, n1)
        lp2 = (m1.view(nq, n1, 1, 1) + way2.view(nq, 1, C2, 1) + w[:, 1].view(nq, 1, 1, K)).reshape(nq, n1 * C2 * K)
        m2 = add_chances(lp2, in2, n2)
        lp, who = [], []
        with torch.no_grad():
            hits = []
            for lo in range(0, nq, chunk):                                  # third step: U2 with a slot or itself
                e2, t = v2[lo:lo + chunk].unsqueeze(-1), want[lo:lo + chunk]
                ex = x[lo:lo + chunk].unsqueeze(2).expand(-1, G, n2, S)
                for k, res in enumerate(alu(torch.cat([ex, e2.expand(-1, G, n2, S), e2], -1),
                                            torch.cat([e2.expand(-1, G, n2, S), ex, e2], -1))):
                    hit = (res == t).all(1).nonzero()
                    hits.append((hit[:, 0] + lo, hit[:, 1], hit[:, 2], torch.full_like(hit[:, 0], k)))
            a = [torch.cat(c) for c in zip(*hits)]
            v1r = v1.unsqueeze(-1).expand(nq, G, n1, C2 * K).reshape(nq, G, -1)
            b = [(k, (res == want).all(1).nonzero())                        # third step: U2 with U1, either way round
                 for k, res in enumerate(alu(torch.stack([v1r, second], -1), torch.stack([second, v1r], -1)))]
            c = [(k, (res == want).all(1).nonzero())                        # two first steps, then both
                 for k, res in enumerate(alu(v1.view(nq, G, 1, n1), v1.view(nq, G, n1, 1)))]
        lp.append(m2[a[0], a[1]] + way3[a[0], a[2]] + w[a[0], 2, a[3]])
        who.append(a[0])
        u2_u1 = torch.stack([g3[:, 0, u2] + g3[:, 1, u1], g3[:, 0, u1] + g3[:, 1, u2]], 1)
        for k, hit in b:
            lp.append(lp2[hit[:, 0], hit[:, 1]] + u2_u1[hit[:, 0], hit[:, 2]] + w[hit[:, 0], 2, k])
            who.append(hit[:, 0])
        for k, hit in c:                                                    # result(N = second's, IN = first's)
            q, ra, rb = hit.T
            lp.append(m1[q, ra] + m1_as_second[q, rb] + u2_u1[q, 1] + w[q, 2, k])
            lp.append(m1[q, rb] + m1_as_second[q, ra] + u2_u1[q, 0] + w[q, 2, k])
            who += [q, q]
        lp, who = torch.cat(lp), torch.cat(who)
        keep = lp > -1e8                                                    # not through a number that is not there
        lp, who = lp[keep], who[keep]
        self.last = {"sets": G, "hits": int(keep.sum()), "first_results": n1, "second_results": n2,
                     "programs_run": nq * (R1 + n1 * C2 * K + n2 * 13 * K + n1 * C2 * K * 2 * K + n1 * n1 * K),
                     "programs_covered": nq * (R1 * C2 * K * C3 * K + R1 * R1 * K)}
        top = torch.full((nq,), -1e30, dtype=lp.dtype, device=lp.device).scatter_reduce(0, who, lp.detach(), "amax")
        total = torch.zeros(nq, dtype=lp.dtype, device=lp.device).scatter_add(0, who, torch.exp(lp - top[who]))
        return -(top + torch.log(total)).mean() / self.flat

    def loss_plain(self, batch):
        """The loss with every program tried one at a time.  Slow; kept as the check on `loss`."""
        G = self.group
        nq = batch["kind"].shape[0] // G
        one = {k: v[::G] for k, v in batch.items()}                         # the choices are the same across a group
        s1, s2, s3, p = self.choices(one)
        g1, g2, g3, w = (self.flat * F.log_softmax(s, -1).double() for s in (s1, s2, s3, p))
        chains, pairs, self.last = search_plain(self.numbers(batch).view(nq, G, SLOTS), batch["answer"].view(nq, G))
        S = SLOTS
        slots = lambda g, wk: (g[:, 0].view(nq, S, 1, 1) + g[:, 1].view(nq, 1, S, 1) + wk.view(nq, 1, 1, K)).reshape(nq, R1)
        lp1, lp2_slots = slots(g1, w[:, 0]), slots(g2[:, :, :S], w[:, 1])
        way2 = torch.cat([g2[:, 0, S:S + 1] + g2[:, 1, :S], g2[:, 0, :S] + g2[:, 1, S:S + 1],
                          g2[:, 0, S:S + 1] + g2[:, 1, S:S + 1]], 1)                         # (nq, C2)
        u1, u2 = S, S + 1
        way3 = torch.cat([g3[:, 0, u2:u2 + 1] + g3[:, 1, :S], g3[:, 0, :S] + g3[:, 1, u2:u2 + 1],
                          g3[:, 0, u2:u2 + 1] + g3[:, 1, u1:u1 + 1], g3[:, 0, u1:u1 + 1] + g3[:, 1, u2:u2 + 1],
                          g3[:, 0, u2:u2 + 1] + g3[:, 1, u2:u2 + 1]], 1)                     # (nq, C3)
        q, r1, c2, k2, c3, k3 = chains.T
        lp = [lp1[q, r1] + way2[q, c2] + w[q, 1, k2] + way3[q, c3] + w[q, 2, k3]]
        q2, ra, rb, k = pairs.T                                             # result(N = rb's, IN = ra's)
        lp.append(lp1[q2, ra] + lp2_slots[q2, rb] + g3[q2, 0, u1] + g3[q2, 1, u2] + w[q2, 2, k])
        lp.append(lp1[q2, rb] + lp2_slots[q2, ra] + g3[q2, 0, u2] + g3[q2, 1, u1] + w[q2, 2, k])
        lp, who = torch.cat(lp), torch.cat([q, q2, q2])
        keep = lp > -1e8                                                    # not through a number that is not there
        lp, who = lp[keep], who[keep]
        self.last["programs_kept"] = int(keep.sum())
        top = torch.full((nq,), -1e30, dtype=lp.dtype, device=lp.device).scatter_reduce(0, who, lp.detach(), "amax")
        total = torch.zeros(nq, dtype=lp.dtype, device=lp.device).scatter_add(0, who, torch.exp(lp - top[who]))
        return -(top + torch.log(total)).mean() / self.flat

    @torch.no_grad()
    def answer(self, batch):
        """Nine choices, made once with no answer in sight; then organ, adapter, organ, adapter, organ."""
        s1, s2, s3, p = self.choices(batch)
        route = torch.stack([s1[:, 0].argmax(-1), s1[:, 1].argmax(-1), p[:, 0].argmax(-1),
                             s2[:, 0].argmax(-1), s2[:, 1].argmax(-1), p[:, 1].argmax(-1),
                             s3[:, 0].argmax(-1), s3[:, 1].argmax(-1), p[:, 2].argmax(-1)], 1)
        v = self.numbers(batch)
        bits = ((v.unsqueeze(-1) >> torch.arange(16, device=v.device)) & 1).double()
        have = torch.cat([v.unsqueeze(-1).double(), bits], -1)              # (b, SLOTS, 17)
        rows = torch.arange(v.shape[0], device=v.device)
        for step in range(3):
            i, n, k = route[:, 3 * step], route[:, 3 * step + 1], route[:, 3 * step + 2]
            y = self.organ(torch.cat([have[rows, i], have[rows, n]], -1))[rows, k]
            if step < 2:
                have = torch.cat([have, self.adapter(y.unsqueeze(-1)).unsqueeze(1)], 1)
        return y.round().long(), route


@torch.no_grad()
def measure(model, kinds: list[int], n: int = 4000, seed: int = 10_001) -> dict:
    model.eval()
    q = questions(n, np.random.default_rng(seed), kinds)
    got, _ = model.answer(to_torch(q))
    ok = got.cpu().numpy() == q["answer"]
    per = np.array([ok[q["combo"] == k].mean() for k in np.unique(q["combo"])])
    model.train()
    return {"right": float(ok.mean()), "kinds_measured": int(len(per)), "kinds_all_right": int((per == 1.0).sum())}


def train(seed: int, steps: int, layouts: int, group: int, lr: float, every: int, keep: list | None = None,
          flat: float = 1.0) -> dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Chain3(group=group).to(DEVICE)
    learned = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    curve, start, run, kept = [], time.time(), 0, 0
    for step in range(1, steps + 1):
        model.flat = min(1.0, flat + (1.0 - flat) * max(0.0, step / steps - 0.5) / 0.3)    # flat for half, sharp by 80%
        loss = model.loss(to_torch(questions(layouts * group, rng, SEEN, group)))
        run, kept = run + model.last["programs_run"], kept + model.last["programs_covered"]
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % every == 0 or step == steps:
            s, h = measure(model, SEEN), measure(model, sorted(HELD))
            curve.append({"step": step, "loss": float(loss), "seen": s["right"], "held": h["right"]})
            print(f"seed {seed} step {step:5d} {time.time() - start:5.0f}s loss {float(loss):8.4f}  trained kinds {s['right']:.3f}  "
                  f"held-out kinds {h['right']:.3f}  ran {model.last['programs_run'] / model.last['programs_covered']:.1%} of the programs", flush=True)
    if keep is not None:
        keep.append(model)
    final = {"seen": measure(model, SEEN, 60_000, 20_002), "held": measure(model, sorted(HELD), 30_000, 20_003)}
    return {"seed": seed, "steps": steps, "layouts": layouts, "group": group, "flat": flat, "learned_parameters": learned,
            "seconds": round(time.time() - start, 1), "programs_run_a_question": run // (steps * layouts),
            "programs_covered_a_question": kept // (steps * layouts), "final": final, "curve": curve}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--layouts", type=int, default=32)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--every", type=int, default=100)
    ap.add_argument("--flat", type=float, default=1.0)
    args = ap.parse_args()
    result = train(args.seed, args.steps, args.layouts, args.group, args.lr, args.every, flat=args.flat)
    os.makedirs("/work/out/compose", exist_ok=True)
    with open(f"/work/out/compose/chain3-seed{args.seed}-steps{args.steps}-layouts{args.layouts}-flat{args.flat}.json", "w") as f:
        json.dump(result, f, indent=1)
    print(json.dumps({k: v for k, v in result.items() if k != "curve"}, indent=1))
