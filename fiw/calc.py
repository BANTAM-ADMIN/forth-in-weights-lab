"""The join with a wider machine: thirteen operations, results at full width.  Design: docs/design-calc.md.

    LM=<Qwen3.5-4B snapshot> MEM=28g ./run.sh --gpu python -u -m fiw.calc train --seed 1
    LM=<Qwen3.5-4B snapshot> MEM=28g ./run.sh --gpu python -u -m fiw.calc measure --seed 1
    LM=<Qwen3.5-4B snapshot> MEM=28g ./run.sh --gpu python -u -m fiw.calc chat --seed 1

Everything is fiw/join.py's final design (a gate; the model's own stream untouched below the join; the
result written from the question's last token on) with three changes:

  - the machine's table has thirteen words: the eight, and subtract, divide, remainder, smaller, larger;
  - a result is two cells, so a sum, a difference and a product of two 16-bit numbers are exact
    (4321 times 17 is 73,457), and a difference may be negative;
  - the number itself is pointed at: the model says "#" and fixed code puts the machine's result there.

A division that does not come out even, or is by zero, is not answered: the machine's remainder shuts the gate.
"""
import argparse
import hashlib
import json
import os
import re
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fiw import join, lm, use

DEVICE, M, SLOTS, OUT = join.DEVICE, join.M, join.SLOTS, "/work/out/calc"
OPS = ("add", "and", "or", "xor", "mul", "eq", "lt", "ult", "sub", "div", "mod", "min", "max")
K = len(OPS)
FLAG = {OPS.index(o) for o in ("eq", "lt", "ult")}
SERVE = (b"variable ja variable jb variable jr variable jh\n"
         b": k+ over + tuck swap u< negate ; : k- 2dup u< >r - r> ; : k/ u/mod swap ; : km u/mod drop 0 ;\n"
         b": kn 2dup u< if drop else nip then 0 ; : kx 2dup u< if nip else drop then 0 ;\n"
         b": k& and 0 ; : k| or 0 ; : k^ xor 0 ; : k= = 0 ; : k< < 0 ; : ku u< 0 ;\n"
         b"create jt ' k+ , ' k& , ' k| , ' k^ , ' um* , ' k= , ' k< , ' ku , ' k- , ' k/ , ' km , ' kn , ' kx ,\n"
         b": serve begin key 97 - jt + @ >r ja @ jb @ r> execute jh ! jr ! again ;\n")
# Wording for the five new operations: (text, which of {a}, {b} is first).  The eight old ones use fiw/lm.py's.
MORE = {
    "sub": [("What is {a} minus {b}?", "a"), ("Subtract {b} from {a}.", "a"), ("{a} - {b} = ?", "a"), ("Compute {a} - {b}.", "a"),
            ("Take {b} away from {a}.", "a"), ("What is left when {b} is subtracted from {a}?", "a"), ("How much is {a} less {b}?", "a"),
            ("Calculate {a} minus {b}.", "a"), ("Decrease {a} by {b}.", "a"), ("From {a}, subtract {b}.", "a")],
    "div": [("What is {a} divided by {b}?", "a"), ("Divide {a} by {b}.", "a"), ("{a} / {b} = ?", "a"), ("Compute {a} / {b}.", "a"),
            ("How many times does {b} go into {a}?", "a"), ("Calculate {a} divided by {b}.", "a"), ("What is the quotient of {a} and {b}?", "a"),
            ("Split {a} into {b} equal parts. How big is each part?", "a"), ("Give me {a} over {b}.", "a")],
    "mod": [("What is the remainder when {a} is divided by {b}?", "a"), ("What is {a} mod {b}?", "a"), ("{a} % {b} = ?", "a"),
            ("Compute {a} modulo {b}.", "a"), ("What is left over when {a} is divided by {b}?", "a"),
            ("Find the remainder of {a} divided by {b}.", "a"), ("Calculate {a} mod {b}.", "a"), ("Dividing {a} by {b} leaves what remainder?", "a")],
    "min": [("Which is smaller, {a} or {b}?", "a"), ("What is the minimum of {a} and {b}?", "a"), ("Give me the smaller of {a} and {b}.", "a"),
            ("min({a}, {b}) = ?", "a"), ("Of {a} and {b}, which is the lesser?", "a"), ("Pick the lower number: {a} or {b}.", "a"),
            ("What is the least of {a} and {b}?", "a")],
    "max": [("Which is larger, {a} or {b}?", "a"), ("What is the maximum of {a} and {b}?", "a"), ("Give me the larger of {a} and {b}.", "a"),
            ("max({a}, {b}) = ?", "a"), ("Of {a} and {b}, which is the greater?", "a"), ("Pick the higher number: {a} or {b}.", "a"),
            ("What is the greatest of {a} and {b}?", "a")],
}
# Added for the second round, after the first round's misses were seen (docs/results-calc.md).
for _op, _lines in {
    "sub": ["How much is {a} minus {b}?", "{a} minus {b} is what?", "If you subtract {b} from {a}, what do you get?", "What's {a} take away {b}?",
            "Subtract {b} from {a} and give me the answer.", "What number is {b} less than {a}?"],
    "div": ["If you divide {a} by {b}, what is the answer?", "{a} divided by {b} is what?", "What's {a} divided by {b}?", "Work out {a} divided by {b}.",
            "What number do you get dividing {a} by {b}?"],
    "mod": ["What remainder do you get dividing {a} by {b}?", "After dividing {a} by {b}, what is the remainder?", "What is left after {a} is divided by {b}?",
            "Remainder of {a} divided by {b}?", "If you divide {a} by {b}, what is left over?"],
    "min": ["Which number is smaller: {a} or {b}?", "Between {a} and {b}, which is the smaller?", "Tell me the smaller of {a} and {b}."],
    "max": ["Which number is larger: {a} or {b}?", "Between {a} and {b}, which is the larger?", "Tell me the larger of {a} and {b}."],
}.items():
    MORE[_op] += [(t, "a") for t in _lines]
HELD = {
    "sub": [("What do you get if you take {b} from {a}?", "a"), ("Find {a} minus {b}.", "a"), ("Reduce {a} by {b}.", "a")],
    "div": [("How many {b}s are there in {a}?", "a"), ("Find {a} divided by {b}.", "a"), ("Share {a} equally among {b}. How much does each get?", "a")],
    "mod": [("What remains after dividing {a} by {b}?", "a"), ("Give the remainder of {a} over {b}.", "a"), ("{a} modulo {b} is what?", "a")],
    "min": [("Out of {a} and {b}, which one is lowest?", "a"), ("Find the smaller number between {a} and {b}.", "a")],
    "max": [("Out of {a} and {b}, which one is highest?", "a"), ("Find the bigger number between {a} and {b}.", "a")],
}
SIZES = {**use.WORDS, "one hundred thousand": 100_000, "one million": 1_000_000}


def alu(n, x):
    """The thirteen results for N op IN, as whole numbers at full width, and which of them the machine will answer."""
    flag = lambda b: b.to(n.dtype) * (M - 1)
    s = lambda v: v - M * (v >> 15)
    safe = x.clamp(min=1)
    value = [n + x, n & x, n | x, n ^ x, n * x, flag(n == x), flag(s(n) < s(x)), flag(n < x), n - x, n // safe, n % safe,
             torch.minimum(n, x), torch.maximum(n, x)]
    shape = torch.broadcast_shapes(n.shape, x.shape)
    yes = torch.ones(shape, dtype=torch.bool, device=n.device)
    valid = [yes] * 9 + [(x > 0) & (n % safe == 0), x > 0, yes, yes]
    return [torch.broadcast_to(v, shape) for v in value], [torch.broadcast_to(v, shape) for v in valid]


def by_reference(route, n, x):
    value, valid = alu(n, x)
    rows = torch.arange(len(n), device=n.device)
    return torch.stack(value, -1)[rows, route[:, 2]], torch.stack(valid, -1)[rows, route[:, 2]]


class Port(join.Port):
    """The machine waiting in the wider `serve`.  A call gives the result at full width and whether it is an answer."""

    def __init__(self, model=None, show=print):
        from fiw import agent35, spec
        self.spec, self.calls = spec, 0
        os.makedirs(OUT, exist_ok=True)
        name = f"{OUT}/cells-{hashlib.sha1(SERVE).hexdigest()[:12]}.json"
        if os.path.exists(name):
            kept = json.load(open(name))
            self.chip, self.cells = agent35.Chip(model, cells=kept["cells"]), kept["at"]
            show(f"the machine, as it was left waiting in serve: boot record of {self.chip.fed:,} tokens")
            return
        chip = self.chip = agent35.Chip(model)
        chip.run()
        for line in SERVE.splitlines(keepends=True) + [b"ja . jb . jr . jh .\n"]:
            chip.type(line)
            out = chip.run()
            assert "error" not in out and "?" not in out, out
        self.cells = [int(v) for v in re.findall(r"\d+", out)[-4:]]
        chip.type(b"serve\n")
        chip.run()
        show(f"the thirteen words typed at the kernel and compiled by it: {chip.checked:,} tokens"
             + (", every one the model's own" if model is not None else " (reference machine only)"))
        if model is not None:
            json.dump({"cells": chip.m.cells, "at": self.cells}, open(name, "w"))

    def call(self, op: int, n: int, x: int) -> tuple[int, bool]:
        if OPS[op] in ("div", "mod") and x == 0:               # fixed code: the machine is not asked to divide by nothing
            return 0, False
        spec, m = self.spec, self.chip.m
        writes = [(self.cells[0], int(n)), (self.cells[1], int(x)), (spec.TAPE, 97 + int(op)), (spec.TAPE + 1, 0), (spec.INP, 0)]
        record = [t for a, v in writes for t in (spec.addr_token(a), spec.val_token(v))] + [spec.STEP]
        for a, v in writes:
            m.cells[a] = v
        m.halted = m.ended = False
        m.tokens += record
        self.chip.feed(record, check=False)
        self.chip.run(limit=50_000)
        if len(m.tokens) > 2_000_000:
            del m.tokens[:-1000]
        self.calls += 1
        lo, hi = int(m.cells[self.cells[2]]), int(m.cells[self.cells[3]])
        if OPS[op] == "div":                                    # the second cell is the remainder: only an even division is an answer
            return lo, hi == 0
        if OPS[op] == "sub":                                    # the second cell is the borrow
            return lo - (M if hi else 0), True
        return lo + M * hi, True


class Head(join.Head):
    def __init__(self, depths: int, size: int, width: int = 256):
        super().__init__(depths, size, width)
        self.pick = nn.Sequential(nn.Linear(depths * size, width), nn.GELU(), nn.Linear(width, K))

    def loss(self, batch):
        s, p = self.choices(batch)
        g, w = self.flat * F.log_softmax(s, -1).double(), self.flat * F.log_softmax(p, -1).double()
        v = batch["value"]
        b = v.shape[0]
        value, valid = alu(v.view(b, 1, SLOTS), v.view(b, SLOTS, 1))
        right = (torch.stack(value, -1) == batch["answer"].view(b, 1, 1, 1)) & torch.stack(valid, -1)
        lp = g[:, 0].view(b, SLOTS, 1, 1) + g[:, 1].view(b, 1, SLOTS, 1) + w.view(b, 1, 1, K)
        return -torch.logsumexp(lp.masked_fill(~right, -1e30).view(b, -1), -1).mean() / self.flat


class Joined(join.Joined):
    def __init__(self, rank: int = 8, at: int | None = None):
        super().__init__(rank, at)
        self.head = Head(len(self.reads), self.size).to(DEVICE)
        self.write = nn.Linear(133, self.size).to(DEVICE)
        nn.init.normal_(self.write.weight, std=0.02)
        self.gate(True)

    def vector(self, value: torch.Tensor) -> torch.Tensor:
        """A result as what is written: its sign, thirty-two bits and ten decimal digits, through the learned map."""
        v = value.long()
        a = v.abs()
        digits = torch.stack([(a // 10 ** d) % 10 for d in range(9, -1, -1)], 1)
        bits = (a.unsqueeze(1) >> torch.arange(32, device=v.device)) & 1
        return self.write(torch.cat([(v < 0).float().unsqueeze(1), bits.float(), F.one_hot(digits, 10).float().flatten(1)], 1))

    @torch.no_grad()
    def decide(self, texts: list[str], port: Port | None = None):
        """For each question: the route, the two numbers, the value, and whether the gate is open.  With `port` the value
        and whether it is an answer come from the machine; without, from its arithmetic in Python."""
        route, n, x, go = self.routes(texts)
        if port is None:
            value, valid = by_reference(route, n, x)
        else:
            got = [port.call(*t) if g else (0, False) for g, *t in zip(go.tolist(), route[:, 2].tolist(), n.tolist(), x.tolist())]
            value, valid = torch.tensor([v for v, _ in got], device=DEVICE), torch.tensor([ok for _, ok in got], device=DEVICE)
        return route, n, x, value, go & valid


class MergedJoined(Joined):
    """The join's learned parts on the merged model of fiw/merge35.py: one set of weights is both halves."""

    def __init__(self, merged, rank: int = 8):
        nn.Module.__init__(self)
        from functools import partial
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(lm.PATH)
        self.blind, self.slots, self.lm = False, SLOTS, [merged.qwen]
        layers = merged.qwen.layers
        self.size, self.depth = merged.meta["qwen_width"], len(layers)
        self.at = self.depth // 2
        self.reads = tuple(self.at * k // 4 for k in (1, 2, 3, 4))
        self.lower, self.upper = nn.ModuleList(), nn.ModuleList()
        for i, layer in enumerate(layers):
            if not hasattr(layer, "self_attn"):
                continue
            for name in ("q_proj", "v_proj"):
                wrapped = join.LowRank(getattr(layer.self_attn, name), rank).to(DEVICE)
                setattr(layer.self_attn, name, wrapped)
                (self.lower if i < self.at else self.upper).append(wrapped)
        self.head = Head(len(self.reads), self.size).to(DEVICE)
        self.write = nn.Linear(133, self.size).to(DEVICE)
        self.kept, self.pending, self.stop = {}, None, False
        for d in self.reads:
            layers[d - 1].register_forward_hook(partial(self.hook, d))
        (self.end,) = self.tok.encode("\n")
        self.gate(True)

    def load(self, kept: dict) -> None:
        """The corrections were learned on the narrow model: they read nothing of the added dims."""
        for part in ("lower", "upper"):
            for sd, m in zip(kept[part], getattr(self, part), strict=True):
                sd["down"] = F.pad(sd["down"], (0, m.down.shape[1] - sd["down"].shape[1]))
        super().load(kept)


# --- questions ------------------------------------------------------------------------------

def said(value: int, task: int, threshold: int, op: int) -> str:
    if op in FLAG:
        return " yes" if value else " no"
    name = use.TASKS[task][1]
    if name == "digits":
        return " #"
    return " " + {"parity": "odd" if value % 2 else "even", "count": str(len(str(value))), "last": str(value % 10),
                  "size": "yes" if value > threshold else "no"}[name]


def filled(texts, values) -> list[str]:
    return [t.replace("#", str(int(v))) for t, v in zip(texts, values)]


def questions(n: int, rng: np.random.Generator, held: bool = False, digits: float = 0.0, only=None) -> dict:
    """One-operation questions in English.  `only`: the operations to ask about (all thirteen if not given)."""
    old = lm.HELD if held else lm.WIDE
    asked = {**{o: old[o] for o in old}, **(HELD if held else MORE)}
    names = [o for o in OPS if (only is None or o in only) and asked.get(o)]
    before, after = lm.BESIDE[held]
    text, nums, used = [], np.zeros((n, SLOTS), dtype=np.int64), np.zeros((n, SLOTS), dtype=bool)
    op, n_slot, in_slot, answer = (np.zeros(n, dtype=np.int64) for _ in range(4))
    task, words = rng.integers(0, len(use.TASKS), n), list(SIZES)
    task[rng.random(n) < digits] = 0
    threshold = np.array([SIZES[words[i]] for i in rng.integers(0, len(words), n)])
    for i in range(n):
        name = names[rng.integers(len(names))]
        how = rng.random()
        a, b = (int(v) for v in (rng.integers(0, 300, 2) if how < 0.3 else rng.integers(0, 4, 2) if how > 0.85 else rng.integers(0, M, 2)))
        if name == "eq" and rng.random() < 0.5:
            b = a
        ask, first = asked[name][rng.integers(len(asked[name]))]
        if name in ("sub", "div", "mod") and rng.random() < 0.35:      # third round: everyday sizes too ("Divide 72 by 9.")
            if name == "div":
                b = int(rng.integers(1, 13))
                a = b * int(rng.integers(0, 21))
            else:
                a, b = int(rng.integers(0, 200)), int(rng.integers(1, 100 if name == "sub" else 13))
            if first != "a":
                a, b = b, a
        elif name in ("div", "mod"):                            # a divisor that is not 0; a division that comes out even
            small = int(rng.integers(1, 300 if rng.random() < 0.8 else M))
            a, b = (a, small) if first == "a" else (small, b)
            if name == "div":
                top = small * int(rng.integers(0, max(1, (M - 1) // small) + 1))
                a, b = (top, small) if first == "a" else (small, top)
        t = (before[rng.integers(len(before))] if rng.random() < 0.4 else "") + ask
        if "{e}" not in t and rng.random() < 0.2:
            t += after[rng.integers(len(after))].replace("{d}", "{e}" if "{d}" in t else "{d}")
        order = re.findall(r"\{(\w)\}", t)
        value = {"a": a, "b": b, "d": int(rng.integers(0, M)), "e": int(rng.integers(0, 1000))}
        for s, key in enumerate(order):
            nums[i, s], used[i, s] = value[key], True
        op[i] = OPS.index(name)
        n_slot[i], in_slot[i] = order.index(first), order.index("b" if first == "a" else "a")
        v, _ = alu(torch.tensor(nums[i, n_slot[i]]), torch.tensor(nums[i, in_slot[i]]))
        answer[i] = int(v[op[i]])
        if op[i] in FLAG or answer[i] < 0:
            task[i] = 0
        sentence = use.TASKS[task[i]][0].format(w=words[list(SIZES.values()).index(threshold[i])])
        text.append(t.format(**value) + sentence + "\nAnswer:")
    return {"text": text, "nums": nums, "used": used, "op": op, "n_slot": n_slot, "in_slot": in_slot, "answer": answer,
            "task": task, "threshold": threshold}


def expected(q: dict, value=None) -> list[str]:
    value = q["answer"] if value is None else value
    return [said(int(v), int(t), int(th), int(op)) for v, t, th, op in zip(value, q["task"], q["threshold"], q["op"])]


def lenient(text: str, q: dict, i: int) -> bool:
    """Is this the right answer, said any way?  For the untouched model."""
    op, name, text = int(q["op"][i]), use.TASKS[int(q["task"][i])][1], text.lower().replace(",", "")
    value = int(q["answer"][i])
    if op in FLAG or name in ("parity", "size"):
        want = ("yes" if value else "no") if op in FLAG else ("odd" if value % 2 else "even") if name == "parity" else \
            ("yes" if value > q["threshold"][i] else "no")
        word = re.search(r"\b(yes|no|true|false|even|odd)\b", text)
        return bool(word) and {"true": "yes", "false": "no"}.get(word.group(1), word.group(1)) == want
    want = {"digits": str(value), "count": str(len(str(value))), "last": str(value % 10)}[name]
    number = re.search(r"-?\d+", text)
    return bool(number) and number.group() == want


# --- training and measuring -----------------------------------------------------------------

def train(seed: int, steps1: int, steps2: int, pool: int, batch: int, batch2: int, lr: float, refuse: str, flat: float = 0.5,
          check: int = 500) -> dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    j = Joined()
    q, tests = questions(pool, rng, digits=0.4), {"seen": questions(check, rng), "held": questions(check, rng, held=True)}
    answers = torch.as_tensor(q["answer"]).to(DEVICE)
    os.makedirs(OUT, exist_ok=True)

    def chosen_right(name, gate=True):
        t = tests[name]
        route, n, x, go = j.routes(t["text"])
        value, valid = by_reference(route, n, x)
        return float(((value.cpu().numpy() == t["answer"]) & valid.cpu().numpy() & (go.cpu().numpy() | (not gate))).mean())

    # 1. The choice: the head and the corrections of the run beside, from answers only.
    params = [p for n_, p in j.head.named_parameters() if not n_.startswith("go.")] + list(j.lower.parameters())
    opt = torch.optim.AdamW([{"params": params[:-len(list(j.lower.parameters()))], "lr": lr, "weight_decay": 0.01},
                             {"params": j.lower.parameters(), "lr": lr / 5, "weight_decay": 0.0}])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [lr, lr / 5], total_steps=steps1, pct_start=0.1)
    curve, start = [], time.time()
    for step in range(1, steps1 + 1):
        j.head.flat = min(1.0, flat + (1.0 - flat) * max(0.0, step / steps1 - 0.5) / 0.3)
        rows = torch.randint(0, pool, (batch,)).tolist()
        loss = j.head.loss({**j.features([q["text"][i] for i in rows]), "answer": answers[rows]})
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if step % max(1, steps1 // 8) == 0 or step == steps1:
            curve.append({"stage": 1, "step": step, "loss": float(loss), "seen": chosen_right("seen", False), "held": chosen_right("held", False)})
            print(f"choice {step:5d} {time.time() - start:5.0f}s loss {float(loss):8.4f}  right value chosen: trained phrasings "
                  f"{curve[-1]['seen']:.3f}  held-out {curve[-1]['held']:.3f}  peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
    for p in list(j.head.parameters()) + list(j.lower.parameters()):
        p.requires_grad_(False)
    del opt, sched
    torch.cuda.empty_cache()

    # 2. The gate, on what it should and should not compute.
    gate_loss = join.train_gate(j, [q["text"][i] for i in rng.permutation(pool)[:6000]], refuse, lr)
    print(f"gate trained, loss {gate_loss:.5f}; gate open and right value chosen, held-out phrasings {chosen_right('held'):.3f}", flush=True)
    torch.save(j.learned(), f"{OUT}/chosen-seed{seed}.pt")

    # 3. Speaking: the write map and the corrections above the join, to say what was written.
    route, n, x, _ = j.routes(q["text"])
    values, _ = by_reference(route, n, x)
    params = list(j.write.parameters()) + list(j.upper.parameters())
    opt = torch.optim.AdamW([{"params": j.write.parameters(), "lr": lr}, {"params": j.upper.parameters(), "lr": lr / 3}], weight_decay=0.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [lr, lr / 3], total_steps=steps2, pct_start=0.1)
    start, flags = time.time(), torch.as_tensor(np.isin(q["op"], list(FLAG)), device=DEVICE)
    for step in range(1, steps2 + 1):
        rows = torch.randint(0, pool, (batch2,)).tolist()
        written = values[rows].clone()                          # sometimes another value: say what is written
        other, kind = torch.rand(batch2, device=DEVICE) < 0.3, torch.rand(batch2, device=DEVICE)
        anything = torch.where(kind < 0.3, torch.randint(0, 300, (batch2,), device=DEVICE),
                               torch.where(kind < 0.6, torch.randint(0, M, (batch2,), device=DEVICE), torch.randint(0, 1 << 32, (batch2,), device=DEVICE)))
        edge = torch.rand(batch2, device=DEVICE)
        anything = torch.where(edge < 0.15, torch.zeros_like(anything), torch.where(edge > 0.9, torch.full_like(anything, M - 1), anything))
        flipped = torch.where(torch.rand(batch2, device=DEVICE) < 0.5, M - 1 - written, anything)
        written = torch.where(other, torch.where(flags[rows], flipped, anything), written)
        part = join.sample(q, rows)
        part["task"] = np.where(written.cpu().numpy() < 0, 0, part["task"])
        loss = j.loss([q["text"][i] for i in rows], written, expected(part, written.tolist()))
        opt.zero_grad()
        loss.backward()
        last = float(loss)
        nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if step % max(1, steps2 // 6) == 0 or step == steps2:
            del loss
            t = join.sample(tests["held"], np.arange(min(200, check)))
            r, tn, tx, value, go = j.decide(t["text"])
            got = [g for lo in range(0, len(value), 40) for g in j.say(t["text"][lo:lo + 40], value[lo:lo + 40], go=go[lo:lo + 40])]
            ok = float(np.mean([a == b for a, b in zip(filled(got, value.tolist()), filled(expected(t), t["answer"]))]))
            curve.append({"stage": 2, "step": step, "loss": last, "held": ok})
            print(f"speaking {step:5d} {time.time() - start:5.0f}s loss {last:7.4f}  right end to end, held-out phrasings {ok:.3f}", flush=True)
    torch.save(j.learned(), f"{OUT}/weights-seed{seed}.pt")
    return {"seed": seed, "steps": [steps1, steps2], "pool": pool, "curve": curve}


@torch.no_grad()
def measure(j: Joined, q: dict, port: Port, batch: int = 32) -> dict:
    n_q, start = len(q["text"]), time.time()
    before = (port.chip.checked, port.chip.seconds)
    route, n, x, value, go = j.decide(q["text"], port)
    reference, valid = by_reference(route, n, x)
    tokens, seconds = port.chip.checked - before[0], port.chip.seconds - before[1]
    print(f"  the machine: {int(go.sum()):,} calls answered, {tokens:,} tokens, {seconds:.0f}s", flush=True)
    swap = torch.roll(value, 1)
    own, swapped, none, alone = [], [], [], []
    for lo in range(0, n_q, batch):
        part, g = q["text"][lo:lo + batch], go[lo:lo + batch]
        own += j.say(part, value[lo:lo + batch], go=g)
        swapped += j.say(part, swap[lo:lo + batch], go=g)
        none += j.say(part, None)
        j.corrections(False)
        alone += j.say(part, None, steps=14)
        j.corrections(True)
        if (lo // batch) % 8 == 7:
            print(f"  said {min(lo + batch, n_q):,} of {n_q:,}, {time.time() - start:.0f}s", flush=True)
    answer = torch.as_tensor(q["answer"]).to(DEVICE)
    opened = go.cpu().numpy()
    chose = (value == answer).cpu().numpy() & opened
    want = filled(expected(q), q["answer"])
    swapped_q = dict(q, task=np.where(swap.cpu().numpy() < 0, 0, q["task"]))
    want_swapped = filled(expected(swapped_q, swap.tolist()), swap)
    ok = np.array([a == b for a, b in zip(filled(own, value.tolist()), want)]) & opened
    differs = np.array([a != b for a, b in zip(want, want_swapped)]) & opened & (swap.cpu().numpy() >= 0)
    follows = np.array([a == b for a, b in zip(filled(swapped, swap.tolist()), want_swapped)])
    unwritten = np.array([a == b for a, b in zip(filled(none, [0] * n_q), want)])
    by_itself = np.array([lenient(t, q, i) for i, t in enumerate(alone)])
    mean = lambda a, sel: float(a[sel].mean()) if sel.any() else None
    by_op = lambda a: {o: mean(a, q["op"] == k) for k, o in enumerate(OPS) if (q["op"] == k).any()}
    hard = np.isin(q["op"], [OPS.index(o) for o in ("mul", "and", "or", "xor", "div", "mod")]) & (q["task"] == 0)
    return {"questions": n_q, "gate_open": float(go.float().mean()),
            "1_choice_right": float(chose.mean()), "choice_by_operation": by_op(chose),
            "2_machine": {"tokens_all_the_models_own": tokens, "seconds": round(seconds),
                          "results_equal_the_arithmetic": float(((value == reference) | ~go).float().mean())},
            "3_end_to_end": {"right": float(ok.mean()), "right_where_choice_right": mean(ok, chose), "by_operation": by_op(ok),
                             "by_asked": {name: mean(ok, np.array([use.TASKS[t][1] == name for t in q["task"]]) & ~np.isin(q["op"], list(FLAG)))
                                          for _, name in use.TASKS}},
            "4_cause": {"says_the_swapped_value": mean(follows, differs), "right_with_nothing_written": float(unwritten.mean())},
            "5_alone": {"untouched_model_right": float(by_itself.mean()), "untouched_by_operation": by_op(by_itself),
                        "untouched_on_mul_and_or_xor_div_mod": mean(by_itself, hard), "joined_on_the_same": mean(ok, hard)},
            "examples": [{"asked": q["text"][i], "wanted": want[i], "joined": filled([own[i]], [int(value[i])])[0], "gate_open": bool(opened[i]),
                          "untouched": alone[i]} for i in range(16)]}


def machine(show=print) -> Port:
    from fiw import forth35
    t = time.time()
    model = forth35.as_model(forth35.build()).to(DEVICE)
    show(f"the machine as a stock model, built in {time.time() - t:.0f}s")
    return Port(model, show)


def loaded(seed: int) -> Joined:
    kept = torch.load(f"{OUT}/weights-seed{seed}.pt", map_location=DEVICE)
    j = Joined()
    j.load(kept)
    return j


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["train", "measure", "chat"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--steps1", type=int, default=5000)
    ap.add_argument("--steps2", type=int, default=4000)
    ap.add_argument("--pool", type=int, default=40_000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--batch2", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--check", type=int, default=500)
    ap.add_argument("--refuse", default=f"{OUT}/gate-train.json", help="train: what the gate is taught not to compute")
    ap.add_argument("--questions", type=int, default=2000)
    ap.add_argument("--phrasings", help="measure: a file of held-out phrasings (for the operations it has) in place of the built-in ones")
    ap.add_argument("--asked", help="measure: a file of questions with their answers, in place of made ones")
    ap.add_argument("--reference", action="store_true")
    args = ap.parse_args()
    import transformers
    transformers.logging.set_verbosity_error()
    if args.what == "train":
        result = train(args.seed, args.steps1, args.steps2, args.pool, args.batch, args.batch2, args.lr, args.refuse, check=args.check)
        json.dump(result, open(f"{OUT}/train-seed{args.seed}.json", "w"), indent=1)
    else:
        j = loaded(args.seed)
        port = Port(None) if args.reference else machine()
        if args.what == "measure":
            rng, only, tag = np.random.default_rng(1000 + args.seed), None, ""
            if args.phrasings:
                theirs = json.load(open(args.phrasings))["phrasings"]
                lm.HELD = {op: [tuple(t) for t in v] for op, v in theirs.items()}
                only, tag = set(theirs), "-" + os.path.basename(args.phrasings)[:-5].replace("join_phrasings", "reworded")
                HELD.clear()
            if args.asked:
                rows = json.load(open(args.asked))["questions"]
                q = {"text": [r["text"] + "\nAnswer:" for r in rows], "op": np.array([OPS.index(r["op"]) for r in rows]),
                     "answer": np.array([r["answer"] for r in rows]), "task": np.zeros(len(rows), dtype=np.int64),
                     "threshold": np.zeros(len(rows), dtype=np.int64)}
                tag = "-" + os.path.basename(args.asked)[:-5]
            else:
                q = questions(args.questions, rng, held=True, only=only)
            result = measure(j, q, port)
            print(json.dumps({k: v for k, v in result.items() if k != "examples"}, indent=1), flush=True)
            json.dump(result, open(f"{OUT}/measure-seed{args.seed}{tag}.json", "w"), indent=1)
        else:
            print("Ask one thing with two whole numbers up to 65,535: add, subtract, multiply, divide, remainder, smaller, larger,\n"
                  "AND, OR, XOR, equal, less. Or ask anything else. An empty line ends.", flush=True)
            while True:
                try:
                    line = input("\n> ").strip()
                except EOFError:
                    break
                if not line:
                    break
                text = line + "\nAnswer:"
                if not join.fits(j.tok, text):
                    go = torch.zeros(1, dtype=torch.bool)
                else:
                    before = port.chip.checked
                    route, n, x, value, go = j.decide([text], port)
                if not bool(go[0]):
                    (plain,) = j.say([text], None, steps=40)
                    print(f"  nothing for the machine (the gate stayed shut). Qwen, untouched:{plain}", flush=True)
                    continue
                (out,) = filled(j.say([text], value, steps=10, go=go), value.tolist())
                j.corrections(False)
                (plain,) = j.say([text], None, steps=14)
                j.corrections(True)
                print(f"  chosen from the hidden state at layer {j.at}: {int(n[0])} {OPS[int(route[0, 2])]} {int(x[0])}\n"
                      f"  the machine: {int(value[0])}   ({port.chip.checked - before:,} tokens, every one the model's own)\n"
                      f"  Qwen, with that written into layer {j.at}:{out}\n"
                      f"  Qwen untouched, for comparison:{plain}", flush=True)
