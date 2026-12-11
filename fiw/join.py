"""The join: one language model directs the Forth machine from its hidden state and takes
the result back into its hidden state.  Design and criteria: docs/design-join.md.

    LM=<Qwen3.5-4B snapshot> MEM=28g ./run.sh --gpu python -u -m fiw.join train --seed 1
    LM=<Qwen3.5-4B snapshot> MEM=28g ./run.sh --gpu python -u -m fiw.join measure --seed 1
    LM=<Qwen3.5-4B snapshot> MEM=28g ./run.sh --gpu python -u -m fiw.join chat --seed 1

One copy of the model.  A head reads its hidden states up to layer `at` and picks two of
the question's numbers and one of eight operations.  The numbers go into two memory cells
of the machine in Qwen3.5 layers (fiw/forth35.py), the operation as one key; a compiled
Forth word runs it.  The result is written into the model's hidden state after layer `at`.
Its later layers and its ordinary output layer say the answer.
"""
import argparse
import hashlib
import json
import os
import re
import time
from functools import partial

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fiw import lm, use                         # questions and what is asked about a result

DEVICE = lm.DEVICE
OPS, K, SLOTS, M = lm.OPS, lm.K, lm.SLOTS, lm.M
FLAGS = 5                                       # operations from here on answer yes or no
OUT = "/work/out/join"
POINT = False                                   # pointing: the model says "#" where the result goes, and fixed code puts it there
# The machine's side: a table of the kernel's own words, and a loop that serves one call a key.
SERVE = (b"variable ja variable jb variable jr\n"
         b"create jt ' + , ' and , ' or , ' xor , ' * , ' = , ' < , ' u< ,\n"
         b": serve begin key 97 - jt + @ >r ja @ jb @ r> execute jr ! again ;\n")


def alu(n, x):
    """The machine's eight results for N op IN on whole numbers (as fiw/compose3.py)."""
    flag = lambda b: b.to(n.dtype) * (M - 1)
    s = lambda v: v - M * (v >> 15)
    return [(n + x) & (M - 1), n & x, n | x, n ^ x, (n * x) & (M - 1), flag(n == x), flag(s(n) < s(x)), flag(n < x)]


class Port:
    """The machine in the weights, waiting in `serve`.  A call writes two cells and gives one key."""

    def __init__(self, model=None, show=print):
        from fiw import agent35, spec           # brings QwenFX's compiler in place of the vendored one
        self.spec = spec
        name = f"{OUT}/cells-{hashlib.sha1(SERVE).hexdigest()[:12]}.json"
        if os.path.exists(name):
            kept = json.load(open(name))
            self.chip, self.cells = agent35.Chip(model, cells=kept["cells"]), kept["at"]
            show(f"the machine, as it was left waiting in serve: boot record of {self.chip.fed:,} tokens")
        else:
            chip = self.chip = agent35.Chip(model)
            chip.run()
            for line in SERVE.splitlines(keepends=True) + [b"ja . jb . jr .\n"]:
                chip.type(line)
                out = chip.run()
                assert "error" not in out and "?" not in out, out
            self.cells = [int(v) for v in re.findall(r"\d+", out)[-3:]]
            chip.type(b"serve\n")
            chip.run()
            show(f"serve typed at the kernel and compiled by it: {chip.checked:,} tokens"
                 + (", every one the model's own" if model is not None else " (reference machine only)"))
            if model is not None:
                os.makedirs(OUT, exist_ok=True)
                json.dump({"cells": chip.m.cells, "at": self.cells}, open(name, "w"))
        self.calls = 0

    def call(self, op: int, n: int, x: int) -> int:
        """N op IN on the machine.  With a model, every token of the run is checked to be the model's own."""
        spec, m = self.spec, self.chip.m
        ja, jb, jr = self.cells
        writes = [(ja, int(n)), (jb, int(x)), (spec.TAPE, 97 + int(op)), (spec.TAPE + 1, 0), (spec.INP, 0)]
        record = [t for a, v in writes for t in (spec.addr_token(a), spec.val_token(v))] + [spec.STEP]
        for a, v in writes:
            m.cells[a] = v
        m.halted = m.ended = False
        m.tokens += record
        self.chip.feed(record, check=False)
        self.chip.run(limit=20_000)
        if len(m.tokens) > 2_000_000:                           # the reference's own list; the model keeps its state
            del m.tokens[:-1000]
        self.calls += 1
        return int(m.cells[jr])


class LowRank(lm.LowRank):
    on = True                                                   # off: the layer as it came

    mask = None                                                 # (b, length, 1): where the correction applies; None is everywhere

    def forward(self, x):
        if not self.on:
            return self.base(x)
        if self.mask is None:
            return super().forward(x)
        fix = self.scale * F.linear(F.linear(x, self.down.to(x.dtype)), self.up.to(x.dtype))
        return self.base(x) + self.mask.to(x.dtype) * fix


class Head(nn.Module):
    """From the hidden states: which two numbers, and which operation.  It never computes."""

    def __init__(self, depths: int, size: int, width: int = 256):
        super().__init__()
        self.width, d = width, depths * size
        self.norm = nn.LayerNorm(size)
        self.ask = nn.Sequential(nn.Linear(d, width), nn.GELU(), nn.Linear(width, 2 * width))
        self.key = nn.Linear(d, width)
        self.pick = nn.Sequential(nn.Linear(d, width), nn.GELU(), nn.Linear(width, K))
        self.go = nn.Sequential(nn.Linear(d, width), nn.GELU(), nn.Linear(width, 1))       # the gate: is there anything to compute?
        self.flat = 1.0

    def going(self, batch):
        return self.go(self.norm(batch["e"].float()).flatten(1)).squeeze(-1)

    def choices(self, batch):
        e, keys = self.norm(batch["e"].float()).flatten(1), self.norm(batch["keys"].float()).flatten(2)
        s = self.ask(e).view(-1, 2, self.width) @ self.key(keys).transpose(1, 2) / self.width ** 0.5
        return s.masked_fill(~batch["used"].unsqueeze(1), -1e9), self.pick(e)

    def loss(self, batch):
        """Answers only: minus the log of the chance of a choice that gives the answer."""
        s, p = self.choices(batch)
        g, w = self.flat * F.log_softmax(s, -1).double(), self.flat * F.log_softmax(p, -1).double()
        v = batch["value"]
        b = v.shape[0]
        right = torch.stack(alu(v.view(b, 1, SLOTS), v.view(b, SLOTS, 1)), -1) == batch["answer"].view(b, 1, 1, 1)
        lp = g[:, 0].view(b, SLOTS, 1, 1) + g[:, 1].view(b, 1, SLOTS, 1) + w.view(b, 1, 1, K)
        return -torch.logsumexp(lp.masked_fill(~right, -1e30).view(b, -1), -1).mean() / self.flat

    @torch.no_grad()
    def route(self, batch):
        """(b, 3): the slot of IN, the slot of N, the operation; and the two numbers."""
        s, p = self.choices(batch)
        r = torch.stack([s[:, 0].argmax(-1), s[:, 1].argmax(-1), p.argmax(-1)], 1)
        rows = torch.arange(r.shape[0], device=r.device)
        return r, batch["value"][rows, r[:, 1]], batch["value"][rows, r[:, 0]]


def by_reference(route, n, x):
    """What the machine gives for a route, by its arithmetic in Python."""
    return torch.stack(alu(n, x), -1)[torch.arange(len(n), device=n.device), route[:, 2]]


class Stop(Exception):
    pass


class Joined(nn.Module):
    def __init__(self, rank: int = 8, at: int | None = None, path: str = lm.PATH):
        super().__init__()
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(path)
        assert self.tok.encode("0123456789") == list(range(lm.DIGIT0, lm.DIGIT0 + 10)), "digits are not single tokens here"
        self.blind, self.slots = False, SLOTS                   # what lm.Language.tokens looks at
        dtype = torch.bfloat16 if DEVICE.type == "cuda" else torch.float32
        self.lm = [AutoModelForCausalLM.from_pretrained(path, dtype=dtype).to(DEVICE).eval()]     # in a list: not ours to save
        for p in self.model.parameters():
            p.requires_grad_(False)
        layers = self.model.model.layers
        self.size, self.depth = self.model.config.hidden_size, len(layers)
        self.at = at or self.depth // 2
        self.reads = tuple(self.at * k // 4 for k in (1, 2, 3, 4))
        self.lower, self.upper = nn.ModuleList(), nn.ModuleList()
        for i, layer in enumerate(layers):
            if not hasattr(layer, "self_attn"):                 # Qwen3.5's running-state layers: left as they are
                continue
            for name in ("q_proj", "v_proj"):
                wrapped = LowRank(getattr(layer.self_attn, name), rank).to(DEVICE)
                setattr(layer.self_attn, name, wrapped)
                (self.lower if i < self.at else self.upper).append(wrapped)
        self.head = Head(len(self.reads), self.size).to(DEVICE)
        self.write = nn.Linear(66, self.size).to(DEVICE)
        nn.init.normal_(self.write.weight, std=0.02)
        self.kept, self.pending, self.stop = {}, None, False
        self.gated = False              # gated: nothing below the join is corrected, and nothing happens unless the gate says so
        for d in self.reads:
            layers[d - 1].register_forward_hook(partial(self.hook, d))
        (self.end,) = self.tok.encode("\n")

    @property
    def model(self):
        return self.lm[0]

    def learned(self) -> dict:
        skip = lambda m: {k: v for k, v in m.state_dict().items() if not k.startswith("base.")}
        return {"gated": self.gated, "point": POINT, "head": self.head.state_dict(), "write": self.write.state_dict(),
                "lower": [skip(m) for m in self.lower], "upper": [skip(m) for m in self.upper], "at": self.at}

    def load(self, kept: dict) -> None:
        assert kept["at"] == self.at
        self.gate(kept.get("gated", False))
        self.head.load_state_dict(kept["head"], strict=False)
        self.write.load_state_dict(kept["write"])
        for mine, theirs in ((self.lower, kept["lower"]), (self.upper, kept["upper"])):
            for m, sd in zip(mine, theirs, strict=True):
                m.load_state_dict(sd, strict=False)

    def gate(self, gated: bool) -> None:
        """Gated: the model's own stream is untouched below the join.  The corrections there act only in a second
        run of those layers, beside it, which the head reads (`features`)."""
        self.gated = gated
        self.corrections(True)

    def corrections(self, on: bool) -> None:
        LowRank.on = on
        for m in self.upper:
            m.on = on
        for m in self.lower:
            m.on = on and not self.gated

    # --- the pass ---------------------------------------------------------------------------

    def hook(self, d, module, args, out):
        h = out[0] if isinstance(out, tuple) else out
        self.kept[d] = h
        if d != self.at:
            return None
        if self.stop:
            raise Stop
        if self.pending is None:
            if self.gated:                                      # the gate is shut: the layers above run as they came
                for m in self.upper:
                    m.mask = torch.zeros(h.shape[0], h.shape[1], 1, device=h.device)
            return None
        if callable(self.pending):                              # live: choose, run the machine, and write, here
            self.pending = self.pending()
        where, vec, *go = self.pending
        vec = F.pad(vec, (0, h.shape[-1] - vec.shape[-1]))      # nothing is written outside Qwen's dims
        here = torch.arange(h.shape[1], device=h.device).unsqueeze(0) >= where.unsqueeze(1)       # the question's last token and on
        if self.gated:                                          # corrections above apply there too, and nowhere else
            here = here & go[0].unsqueeze(1) if go else here
            for m in self.upper:
                m.mask = here.unsqueeze(-1)
        h = h + here.unsqueeze(-1).to(h.dtype) * vec.to(h.dtype).unsqueeze(1)
        return (h, *out[1:]) if isinstance(out, tuple) else h

    def seen(self, value, pos, used, last) -> dict:
        """What the head reads, from the layers kept so far."""
        h = torch.stack([self.kept[d][..., :self.size] for d in self.reads], 2)     # (a merged model is wider; Qwen's dims come first)
        rows = torch.arange(h.shape[0], device=h.device)
        return {"e": h[rows, last], "keys": h[rows.unsqueeze(1), pos[:, :SLOTS]], "value": value[:, :SLOTS], "used": used[:, :SLOTS]}

    def features(self, texts: list[str]) -> dict:
        """The first `at` layers only."""
        t, value, pos, used, mask = lm.Language.tokens(self, texts)
        self.stop = True
        for m in self.lower:                                    # gated: this is the second run, with its corrections
            m.on = True
        try:
            self.model.model(**t)
        except Stop:
            pass
        finally:
            self.stop = False
            for m in self.lower:
                m.on = LowRank.on and not self.gated
        return self.seen(value, pos, used, mask.sum(1) - 1)

    @torch.no_grad()
    def routes(self, texts: list[str], batch: int = 128):
        """For each question: the route, N and IN."""
        parts = []
        for lo in range(0, len(texts), batch):
            f = self.features(texts[lo:lo + batch])
            r, n, x = self.head.route(f)
            go = self.head.going(f) > 0 if self.gated else torch.ones(len(n), dtype=torch.bool, device=DEVICE)
            if self.gated:                                      # fixed code: a number past the machine's 16-bit cells is not for it
                go, n, x = go & (n < M) & (x < M), n.clamp(max=M - 1), x.clamp(max=M - 1)
            parts.append((r, n, x, go))
        return tuple(torch.cat([p[k] for p in parts]) for k in range(4))

    def vector(self, value: torch.Tensor) -> torch.Tensor:
        """A result as what is written: its five decimal digits and sixteen bits, through the learned map."""
        v = value.long()
        digits = torch.stack([(v // 10 ** d) % 10 for d in (4, 3, 2, 1, 0)], 1)
        bits = (v.unsqueeze(1) >> torch.arange(16, device=v.device)) & 1
        return self.write(torch.cat([F.one_hot(digits, 10).float().flatten(1), bits.float()], 1))

    def run(self, ids, mask, pending):
        self.pending = pending
        try:
            return self.model.model(input_ids=ids, attention_mask=mask).last_hidden_state
        finally:
            self.pending = None
            for m in self.upper:
                m.mask = None

    def logits(self, hidden):
        return self.model.lm_head(hidden).float()

    def laid_out(self, texts, extra: int):
        t, value, pos, used, mask = lm.Language.tokens(self, texts)
        ids, length = t["input_ids"], mask.sum(1)
        pad = torch.full((ids.shape[0], extra), self.tok.pad_token_id, device=DEVICE)
        return torch.cat([ids, pad], 1), torch.cat([mask.long(), torch.zeros_like(pad)], 1), length, (value, pos, used)

    def loss(self, texts: list[str], value: torch.Tensor, targets: list[str]) -> torch.Tensor:
        """Ordinary next-token training on the answer, with the value written in."""
        want = [self.tok.encode(t) + [self.end] for t in targets]
        ids, mask, length, _ = self.laid_out(texts, max(len(w) for w in want))
        labels = torch.full_like(ids, -100)
        for i, w in enumerate(want):
            at = int(length[i])
            ids[i, at:at + len(w)], mask[i, at:at + len(w)] = torch.tensor(w, device=DEVICE), 1
            labels[i, at - 1:at - 1 + len(w)] = torch.tensor(w, device=DEVICE)
        hidden = self.run(ids, mask, (length - 1, self.vector(value)))
        keep = labels >= 0
        return F.cross_entropy(self.logits(hidden[keep]), labels[keep])

    @torch.no_grad()
    def say(self, texts: list[str], value: torch.Tensor | None, steps: int = 8, port: Port | None = None, go=None):
        """Greedy, through the model's own output layer.  With `port`, live: the choice is made and the
        machine run inside the pass, at layer `at`.  Returns what was said (and, live, what was written)."""
        ids, mask, length, (number, pos, used) = self.laid_out(texts, steps)
        rows = torch.arange(ids.shape[0], device=DEVICE)
        go = torch.ones(len(texts), dtype=torch.bool, device=DEVICE) if go is None else go
        pending, live = None if value is None else (length - 1, self.vector(value), go), {}
        if value is None and self.gated and port is None and LowRank.on:     # the gate open, and nothing written
            pending = (length - 1, torch.zeros(len(texts), self.size, device=DEVICE), go)

        if port is not None and self.gated:                     # the run beside: choose, and run the machine, before the model's own pass
            route, n, x = self.head.route(seen := self.features(texts))
            go = (self.head.going(seen) > 0) & (n < M) & (x < M)
            n, x = n.clamp(max=M - 1), x.clamp(max=M - 1)
            got = torch.tensor([port.call(*t) if g else 0 for g, *t in zip(go.tolist(), route[:, 2].tolist(), n.tolist(), x.tolist())], device=DEVICE)
            live.update(route=route, value=got, go=go)
            pending, port_now = (length - 1, self.vector(got), go), None
        else:
            port_now = port

        def choose():
            seen = self.seen(number, pos, used, length - 1)
            route, n, x = self.head.route(seen)
            go = self.head.going(seen) > 0 if self.gated else torch.ones(len(texts), dtype=torch.bool, device=DEVICE)
            got = torch.tensor([port.call(*t) if g else 0 for g, *t in zip(go.tolist(), route[:, 2].tolist(), n.tolist(), x.tolist())], device=DEVICE)
            live.update(route=route, value=got, go=go)
            return length - 1, self.vector(got), go

        new = []
        for j in range(steps):
            first = port_now is not None and j == 0
            hidden = self.run(ids, mask, choose if first else pending)
            if first:
                pending = (length - 1, self.vector(live["value"]), live["go"])
            new.append(self.logits(hidden[rows, length - 1 + j]).argmax(-1))
            ids[rows, length + j], mask[rows, length + j] = new[-1], 1
        out = []
        for row in torch.stack(new, 1).tolist():
            out.append(self.tok.decode(row[:row.index(self.end)] if self.end in row else row))
        return (out, live) if port is not None else out


# --- questions ------------------------------------------------------------------------------

def said(value: int, task: int, threshold: int, op: int) -> str:
    if op >= FLAGS:
        return " yes" if value else " no"
    if POINT and use.TASKS[task][1] == "digits":
        return " #"
    return use.said(value, use.TASKS[task][1], threshold)


def questions(n: int, rng: np.random.Generator, held: bool = False, digits: float = 0.0) -> dict:
    """One-operation questions in English (fiw/lm.py), digits and all; a number result may be asked about."""
    q = lm.questions(n, rng, held, wide=not held)
    q["task"] = rng.integers(0, len(use.TASKS), n)
    q["task"][(q["op"] >= FLAGS) | (rng.random(n) < digits)] = 0      # `digits`: more often just the result (training)
    words = list(use.WORDS)
    pick = rng.integers(0, len(words), n)
    q["threshold"] = np.array([use.WORDS[words[i]] for i in pick])
    q["text"] = [t.replace("\nAnswer:", use.TASKS[k][0].format(w=words[w]) + "\nAnswer:") for t, k, w in zip(q["text"], q["task"], pick)]
    return q


def people(file: str, times: int = 1, tok=None) -> dict:
    """Word problems people wrote that are one addition or one multiplication (fiw/join_people.py), as questions."""
    rows = [r for r in json.load(open(file))["within"] if tok is None or fits(tok, r["text"] + "\nAnswer:")] * times
    n = len(rows)
    q = {"text": [], "nums": np.zeros((n, SLOTS), dtype=np.int64), "used": np.zeros((n, SLOTS), dtype=bool),
         "op": np.zeros(n, dtype=np.int64), "n_slot": np.zeros(n, dtype=np.int64), "in_slot": np.zeros(n, dtype=np.int64),
         "answer": np.zeros(n, dtype=np.int64), "task": np.zeros(n, dtype=np.int64), "threshold": np.zeros(n, dtype=np.int64)}
    for i, r in enumerate(rows):
        seen = [int(v) for v in re.findall(r"\d+", r["text"])][:SLOTS]
        q["text"].append(r["text"] + "\nAnswer:")
        q["nums"][i, :len(seen)], q["used"][i, :len(seen)] = seen, True
        q["op"][i], q["answer"][i] = OPS.index(r["op"]), r["answer"]
        q["n_slot"][i], q["in_slot"][i] = seen.index(r["a"]), len(seen) - 1 - seen[::-1].index(r["b"])
    return q


def joined(a: dict, b: dict) -> dict:
    return {k: (a[k] + b[k] if isinstance(a[k], list) else np.concatenate([a[k], b[k]])) for k in a}


def expected(q: dict, value=None) -> list[str]:
    value = q["answer"] if value is None else value
    return [said(int(v), int(t), int(th), int(op)) for v, t, th, op in zip(value, q["task"], q["threshold"], q["op"])]


def filled(texts: list[str], values) -> list[str]:
    """Each "#" the model said, replaced by the value in the machine's result cell.  Fixed code; nothing learned."""
    return [t.replace("#", str(int(v))) for t, v in zip(texts, values)]


def chat(tok, text: str) -> str:
    return tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True, enable_thinking=False)


def fits(tok, text: str) -> bool:
    """No more numbers than the fixed code has places for."""
    digit = [lm.DIGIT0 <= t < lm.DIGIT0 + 10 for t in tok.encode(text)]
    return sum(d and not (i and digit[i - 1]) for i, d in enumerate(digit)) <= SLOTS


def lenient(text: str, q: dict, i: int) -> bool:
    """Is this the right answer, said any way?  For the untouched model, which was not taught our form."""
    op, task, text = int(q["op"][i]), use.TASKS[int(q["task"][i])][1], text.lower().replace(",", "")
    a, b = (int(v) for v in (q["nums"][i, q["n_slot"][i]], q["nums"][i, q["in_slot"][i]]))
    want = (" yes" if q["answer"][i] else " no") if op >= FLAGS else use.said(int(q["answer"][i]), task, int(q["threshold"][i]))
    want = want.strip()                                         # the answer itself, never the pointing mark
    if op >= FLAGS or task in ("parity", "size"):
        word = re.search(r"\b(yes|no|true|false|even|odd)\b", text)
        return bool(word) and {"true": "yes", "false": "no"}.get(word.group(1), word.group(1)) == want
    number = re.search(r"-?\d+", text)
    if not number:
        return False
    full = {"add": a + b, "mul": a * b}.get(OPS[op])            # the answer with no 16-bit wrap is right too
    if full is not None and task == "digits" and int(number.group()) == full:
        return True
    return number.group() == want


# --- training and measuring -----------------------------------------------------------------

def sample(q: dict, rows) -> dict:
    return {k: ([v[i] for i in rows] if isinstance(v, list) else v[rows]) for k, v in q.items()}


def train(seed: int, steps1: int, steps2: int, pool: int, batch: int, lr: float, rank: int, at: int | None, flat: float = 0.5, check: int = 500,
          batch2: int | None = None, resume: bool = False, name: str = "", gated: str | None = None,
          more: str | None = None) -> dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    j = Joined(rank, at)
    print(f"language model: {sum(p.numel() for p in j.model.parameters()):,} parameters, {j.depth} layers; the join is after layer {j.at}; "
          f"the head reads layers {j.reads}; corrections on {len(j.lower) // 2} attention layers below and {len(j.upper) // 2} above", flush=True)
    q = questions(pool, rng, digits=0.4)
    if more:                                                    # people's one-step word problems, a tenth of what is trained on
        extra = people(more, max(1, pool // 10 // len(json.load(open(more))["within"])), j.tok)
        q, pool = joined(q, extra), pool + len(extra["text"])
        print(f"with {len(extra['text']):,} askings of people's word problems", flush=True)
    tests = {"seen": questions(check, rng), "held": questions(check, rng, held=True)}
    answers = torch.as_tensor(q["answer"]).to(DEVICE)

    def chosen_right(name):
        t = tests[name]
        route, n, x, go = j.routes(t["text"])
        return float(((by_reference(route, n, x).cpu().numpy() == t["answer"]) & go.cpu().numpy()).mean())

    # 1. The choice: the head and the corrections below the join, from answers only.
    params = list(j.head.parameters()) + list(j.lower.parameters())
    opt = torch.optim.AdamW([{"params": j.head.parameters(), "lr": lr, "weight_decay": 0.01},
                             {"params": j.lower.parameters(), "lr": lr / 5, "weight_decay": 0.0}])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [lr, lr / 5], total_steps=steps1, pct_start=0.1)
    curve, start = [], time.time()
    chosen = f"{OUT}/chosen-seed{seed}{'-gated' if gated else ''}.pt"                    # the first stage, kept: the second can be run again alone
    if resume:
        j.load(torch.load(chosen, map_location=DEVICE))
        print(f"the choice as trained before: right value on held-out phrasings {chosen_right('held'):.3f}", flush=True)
    if gated and not resume:                                   # the choice as trained (head and corrections below); learn only the gate
        j.load(torch.load(f"{OUT}/chosen-seed{seed}.pt", map_location=DEVICE))
        j.gate(True)
        print(f"right value chosen on held-out phrasings {chosen_right('held'):.3f} before the gate is trained (it starts at random)", flush=True)
        curve.append({"stage": 1, "gate_loss": train_gate(j, q["text"][:6000] if not more else [q["text"][i] for i in rng.permutation(pool)[:6000]], gated, lr), "held": chosen_right("held")})
        print(f"gate trained; gate open and right value chosen, held-out phrasings {curve[-1]['held']:.3f}", flush=True)
    for step in range(1, 0 if resume or gated else steps1 + 1):
        j.head.flat = min(1.0, flat + (1.0 - flat) * max(0.0, step / steps1 - 0.5) / 0.3)
        rows = torch.randint(0, pool, (batch,)).tolist()
        loss = j.head.loss({**j.features([q["text"][i] for i in rows]), "answer": answers[rows]})
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if step % max(1, steps1 // 8) == 0 or step == steps1:
            curve.append({"stage": 1, "step": step, "loss": float(loss), "seen": chosen_right("seen"), "held": chosen_right("held")})
            print(f"choice {step:5d} {time.time() - start:5.0f}s loss {float(loss):8.4f}  right value chosen: trained phrasings "
                  f"{curve[-1]['seen']:.3f}  held-out {curve[-1]['held']:.3f}  peak {torch.cuda.max_memory_allocated() / 2**30 if DEVICE.type == 'cuda' else 0:.1f} GB", flush=True)
    seconds1 = time.time() - start
    os.makedirs(OUT, exist_ok=True)
    if not resume:
        torch.save(j.learned(), chosen)
    del opt, sched
    if steps2 == 0:                                             # the choice only (the gate and the speaking come in a later run)
        return {"seed": seed, "at": j.at, "steps": [steps1, 0], "train_seconds": [round(seconds1), 0], "curve": curve}
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    batch = batch2 or batch
    for p in list(j.head.parameters()) + list(j.lower.parameters()):
        p.requires_grad_(False)

    # 2. Speaking: the write map and the corrections above the join, to say what was written.
    route, n, x, _ = j.routes(q["text"])
    values = by_reference(route, n, x)
    print(f"the chosen value is right on {float((values.cpu().numpy() == q['answer']).mean()):.4f} of the training questions", flush=True)
    params = list(j.write.parameters()) + list(j.upper.parameters())
    opt = torch.optim.AdamW([{"params": j.write.parameters(), "lr": lr}, {"params": j.upper.parameters(), "lr": lr / 3}], weight_decay=0.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [lr, lr / 3], total_steps=steps2, pct_start=0.1)
    start = time.time()
    for step in range(1, steps2 + 1):
        rows = torch.randint(0, pool, (batch,)).tolist()
        written = values[rows].clone()                          # sometimes another value: say what is written
        other = torch.rand(batch, device=DEVICE) < 0.3
        flags = torch.as_tensor(q["op"][rows] >= FLAGS, device=DEVICE)
        anything = torch.where(torch.rand(batch, device=DEVICE) < 0.5, torch.randint(0, M, (batch,), device=DEVICE),
                               torch.randint(0, 300, (batch,), device=DEVICE))
        edge = torch.rand(batch, device=DEVICE)                 # the ends matter: 0 is "no", and 65,535 is a flag
        anything = torch.where(edge < 0.15, torch.zeros_like(anything), torch.where(edge > 0.9, torch.full_like(anything, M - 1), anything))
        flipped = torch.where(torch.rand(batch, device=DEVICE) < 0.5, M - 1 - written, anything)   # a flag: the other flag, or any value
        written = torch.where(other, torch.where(flags, flipped, anything), written)
        loss = j.loss([q["text"][i] for i in rows], written, expected(sample(q, rows), written.tolist()))
        opt.zero_grad()
        loss.backward()
        last = float(loss)
        nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if step % max(1, steps2 // 6) == 0 or step == steps2:
            t = sample(tests["held"], np.arange(min(200, check)))
            r, tn, tx, _ = j.routes(t["text"])
            del loss
            written = by_reference(r, tn, tx)
            got = [g for lo in range(0, len(written), 40) for g in j.say(t["text"][lo:lo + 40], written[lo:lo + 40])]
            ok = float(np.mean([a == b for a, b in zip(got, expected(t))]))
            curve.append({"stage": 2, "step": step, "loss": last, "held": ok})
            print(f"speaking {step:5d} {time.time() - start:5.0f}s loss {last:7.4f}  right end to end, held-out phrasings {ok:.3f}  peak {torch.cuda.max_memory_allocated() / 2**30 if DEVICE.type == 'cuda' else 0:.1f} GB", flush=True)
    os.makedirs(OUT, exist_ok=True)
    torch.save(j.learned(), f"{OUT}/weights-seed{seed}{name}.pt")
    learned = sum(p.numel() for m in (j.head, j.write) for p in m.parameters()) \
        + sum(m.down.numel() + m.up.numel() for m in list(j.lower) + list(j.upper))
    return {"seed": seed, "at": j.at, "reads": j.reads, "rank": rank, "pool": pool, "batch": batch, "steps": [steps1, steps2],
            "learned_parameters": learned, "train_seconds": [round(seconds1), round(time.time() - start)], "curve": curve}


def train_gate(j: Joined, arithmetic: list[str], file: str, lr: float = 1e-3, steps: int = 4000) -> float:
    """The gate alone, on the hidden states of the run beside: our questions against everything in `file`.
    `file` has "train" (ordinary questions) and may have "hard" (arithmetic the machine does not do); half of what
    the gate is shown to refuse comes from each.  Every one is asked two ways, as chat and in the join's form."""
    for p in j.head.go.parameters():
        p.requires_grad_(True)
    kinds = json.load(open(file))
    with torch.no_grad():
        read = lambda texts: torch.cat([j.features(texts[lo:lo + 128])["e"].half() for lo in range(0, len(texts), 128)])
        have = read(arithmetic)
        no = []
        for key in ("train", "hard"):
            other = [t for t in kinds.get(key, []) if fits(j.tok, chat(j.tok, t))]
            if other:
                no.append(read([t + "\nAnswer:" for t in other] + [chat(j.tok, t) for t in other]))
    print(f"the gate: {len(have):,} questions to compute, " + " and ".join(f"{len(x):,}" for x in no) + " askings not to", flush=True)
    opt = torch.optim.AdamW(j.head.go.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    for step in range(steps):
        rows = torch.randint(0, len(have), (256,), device=DEVICE)
        refuse = torch.cat([x[torch.randint(0, len(x), (256 // len(no),), device=DEVICE)] for x in no])
        gate = j.head.going({"e": torch.cat([have[rows], refuse])})
        loss = F.binary_cross_entropy_with_logits(gate, torch.cat([torch.ones(256, device=DEVICE), torch.zeros(len(refuse), device=DEVICE)]))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    for p in j.head.go.parameters():
        p.requires_grad_(False)
    return float(loss)


@torch.no_grad()
def measure(j: Joined, q: dict, port: Port, batch: int = 32, live: int = 50) -> dict:
    """The criteria of docs/design-join.md on one set of questions."""
    n_q, start = len(q["text"]), time.time()
    route, n, x, go = j.routes(q["text"])
    values = by_reference(route, n, x)
    before = (port.chip.checked, port.chip.seconds)
    on_machine = torch.tensor([port.call(*t) for t in zip(route[:, 2].tolist(), n.tolist(), x.tolist())], device=DEVICE)
    tokens, seconds = port.chip.checked - before[0], port.chip.seconds - before[1]
    print(f"  the machine: {n_q:,} calls, {tokens:,} tokens, {seconds:.0f}s", flush=True)
    swap = torch.roll(on_machine, 1)
    flags = torch.as_tensor(q["op"] >= FLAGS, device=DEVICE)        # added after the first run: a swap that keeps the kind of
    kind = on_machine.clone()                                       # answer. A flag becomes the other flag; a number, another's number
    kind[~flags] = torch.roll(on_machine[~flags], 1)
    kind[flags] = M - 1 - on_machine[flags]
    own, swapped, none, alone, kinded = [], [], [], [], []
    for lo in range(0, n_q, batch):
        part = q["text"][lo:lo + batch]
        g = go[lo:lo + batch]                                   # where the gate is shut the model answers as it came
        own += j.say(part, on_machine[lo:lo + batch], go=g)
        swapped += j.say(part, swap[lo:lo + batch], go=g)
        none += j.say(part, None)
        kinded += j.say(part, kind[lo:lo + batch], go=g)
        j.corrections(False)
        alone += j.say(part, None, steps=12)
        j.corrections(True)
        print(f"  said {min(lo + batch, n_q):,} of {n_q:,}, {time.time() - start:.0f}s", flush=True)
    pointed = float(np.mean(["#" in t for t in own]))
    own, swapped, kinded = filled(own, on_machine), filled(swapped, swap), filled(kinded, kind)
    want, want_swapped = filled(expected(q), q["answer"]), filled(expected(q, swap.tolist()), swap)
    chose = (values.cpu().numpy() == q["answer"]) & go.cpu().numpy()
    ok = np.array([a == b for a, b in zip(own, want)])
    differs = np.array([a != b for a, b in zip(want, want_swapped)])
    follows = np.array([a == b for a, b in zip(swapped, want_swapped)])
    want_kind = filled(expected(q, kind.tolist()), kind)
    differs_kind = np.array([a != b for a, b in zip(want, want_kind)])
    follows_kind = np.array([a == b for a, b in zip(kinded, want_kind)])
    unwritten = np.array([a == b for a, b in zip(none, want)])
    by_itself = np.array([lenient(t, q, i) for i, t in enumerate(alone)])
    joined_lenient = np.array([lenient(t, q, i) for i, t in enumerate(own)])
    tasks = np.array([use.TASKS[t][1] for t in q["task"]])
    mean = lambda a, sel: float(a[sel].mean()) if sel.any() else None
    by_op = lambda a, sel=True: {o: mean(a, (q["op"] == k) & sel) for k, o in enumerate(OPS)}
    by_asked = lambda a, sel=True: {name: mean(a, (tasks == name) & (q["op"] < FLAGS) & sel) for _, name in use.TASKS}
    by_task = lambda a, sel=True: {name: mean(a, (tasks == name) & (q["op"] < FLAGS) & sel) for _, name in use.TASKS}
    first = sample(q, np.arange(min(live, n_q)))                # one pass, paused at the join, against the batched path
    said_live, seen_live = j.say(first["text"], None, port=port)
    hard = np.isin(q["op"], [OPS.index(o) for o in ("mul", "and", "or", "xor")]) & (tasks == "digits")
    return {"questions": n_q, "gated": j.gated, "gate_open": float(go.float().mean()), "pointing": POINT, "answers_that_pointed": pointed,
            "1_choice_right": float(chose.mean()),
            "2_machine": {"calls": n_q, "tokens_all_the_models_own": tokens, "tokens_a_call": round(tokens / n_q), "seconds": round(seconds),
                          "results_equal_hexaforths": float((on_machine == values).float().mean())},
            "3_end_to_end": {"right": float(ok.mean()), "right_where_choice_right": mean(ok, chose), "by_operation": by_op(ok), "by_asked": by_task(ok)},
            "4_cause": {"says_the_swapped_value": mean(follows, differs),
                        "same_kind_swap_says_the_written_value": mean(follows_kind, differs_kind),
                        "same_kind_swap_by_operation": by_op(follows_kind, differs_kind), "same_kind_swap_by_asked": by_asked(follows_kind, differs_kind), "by_operation": by_op(follows, differs),
                        "right_with_nothing_written": float(unwritten.mean()), "nothing_written_by_operation": by_op(unwritten)},
            "5_alone": {"untouched_model_right": float(by_itself.mean()), "joined_right_graded_the_same_way": float(joined_lenient.mean()),
                        "untouched_on_mul_and_or_xor_digits": mean(by_itself, hard), "joined_on_mul_and_or_xor_digits": mean(joined_lenient, hard),
                        "untouched_by_operation": by_op(by_itself), "joined_by_operation": by_op(joined_lenient)},
            "6_one_pass": {"questions": len(said_live), "same_output": float(np.mean([a == b for a, b in zip(filled(said_live, seen_live["value"].tolist()), own)])),
                           "same_value": float((seen_live["value"] == torch.where(go, on_machine, 0)[:len(said_live)]).float().mean())},
            "examples": [{"asked": q["text"][i], "wanted": want[i], "joined": own[i], "swapped_to": want_swapped[i], "said_then": swapped[i],
                          "nothing_written": none[i], "untouched": alone[i]} for i in range(12)]}


def machine(show=print) -> Port:
    from fiw import forth35
    t = time.time()
    model = forth35.as_model(forth35.build()).to(DEVICE)
    show(f"the machine as a stock model, built in {time.time() - t:.0f}s")
    return Port(model, show)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["train", "measure", "chat", "regate"])
    ap.add_argument("--to", help="regate: the name to save under")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--steps1", type=int, default=1500)
    ap.add_argument("--steps2", type=int, default=1500)
    ap.add_argument("--pool", type=int, default=30_000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--at", type=int)
    ap.add_argument("--point", action="store_true", help="the model says # where the result goes; fixed code fills it in")
    ap.add_argument("--more-people", help="train: people's one-step word problems to train on as well (a split file from SVAMP)")
    ap.add_argument("--people", help="measure: people's one-step word problems in place of the made questions")
    ap.add_argument("--more-phrasings", help="a file of further phrasings to train on")
    ap.add_argument("--phrasings", help="a file of held-out phrasings to measure on in place of the built-in ones")
    ap.add_argument("--gated", help="a file of ordinary questions: leave the model below the join untouched and learn a gate")
    ap.add_argument("--held-only", action="store_true", help="measure the held-out phrasings only")
    ap.add_argument("--name", default="", help="added to the names of the files written")
    ap.add_argument("--batch2", type=int, help="questions at once in the second stage, if not --batch")
    ap.add_argument("--resume", action="store_true", help="keep the choice as trained before; train only the speaking")
    ap.add_argument("--check", type=int, default=500, help="questions in each check during training")
    ap.add_argument("--questions", type=int, default=2000)
    ap.add_argument("--reference", action="store_true", help="the machine's reference only, with no model of it (for trying the code)")
    args = ap.parse_args()
    import transformers
    transformers.logging.set_verbosity_error()
    POINT = args.point
    if args.phrasings:                                         # held-out phrasings from somewhere else (fiw/join_check.py)
        lm.HELD = {op: [tuple(t) for t in v] for op, v in json.load(open(args.phrasings))["phrasings"].items()}
    if args.more_phrasings:                                    # more wording to train on (a second batch from fiw/join_check.py)
        for op, v in json.load(open(args.more_phrasings))["phrasings"].items():
            lm.WIDE[op] = lm.WIDE[op] + [tuple(t) for t in v]
    if args.what == "regate":                                  # the gate trained again on other questions; nothing else changes
        kept = torch.load(f"{OUT}/weights-seed{args.seed}{args.name}.pt", map_location=DEVICE)
        POINT = kept.get("point", False)
        j = Joined(args.rank, kept["at"])
        j.load(kept)
        torch.manual_seed(args.seed)
        q = questions(6000, np.random.default_rng(args.seed))
        print(f"gate loss {train_gate(j, q['text'], args.gated, args.lr):.5f}", flush=True)
        torch.save(j.learned(), f"{OUT}/weights-seed{args.seed}{args.to}.pt")
    elif args.what == "train":
        result = train(args.seed, args.steps1, args.steps2, args.pool, args.batch, args.lr, args.rank, args.at, check=args.check,
                       batch2=args.batch2, resume=args.resume, name=args.name, gated=args.gated, more=args.more_people)
        json.dump(result, open(f"{OUT}/train-seed{args.seed}{args.name}.json", "w"), indent=1)
        print(json.dumps({k: v for k, v in result.items() if k != "curve"}, indent=1))
    else:
        kept = torch.load(f"{OUT}/weights-seed{args.seed}{args.name}.pt", map_location=DEVICE)
        POINT = kept.get("point", False)
        j = Joined(args.rank, kept["at"])
        j.load(kept)
        port = Port(None) if args.reference else machine()
        if args.what == "measure":
            rng = np.random.default_rng(1000 + args.seed)
            result = {}
            if args.people:
                print("people's word problems", flush=True)
                result["held_out_phrasings"] = measure(j, people(args.people, 1, j.tok), port)
                print(json.dumps({k: v for k, v in result["held_out_phrasings"].items() if k != "examples"}, indent=1), flush=True)
                json.dump(result, open(f"{OUT}/measure-seed{args.seed}{args.name}-people.json", "w"), indent=1)
                raise SystemExit
            for name, held in (("held_out_phrasings", True), ("trained_phrasings", False))[:1 if args.held_only else 2]:
                print(name, flush=True)
                result[name] = measure(j, questions(args.questions if held else args.questions // 2, rng, held), port)
                print(json.dumps({k: v for k, v in result[name].items() if k != "examples"}, indent=1), flush=True)
            json.dump(result, open(f"{OUT}/measure-seed{args.seed}{args.name}{('-' + os.path.basename(args.phrasings)[:-5].replace('join_phrasings', 'reworded')) if args.phrasings else ''}.json", "w"), indent=1)
        else:
            print("Ask one thing with two numbers: a sum, a product, AND, OR, XOR, equal, less (signed or unsigned).\n"
                  "The numbers must be whole and below 65,536. Or ask anything else. An empty line ends.", flush=True)
            while True:
                try:
                    line = input("\n> ").strip()
                except EOFError:
                    break
                if not line:
                    break
                before = port.chip.checked
                try:
                    (text,), seen = j.say([line + "\nAnswer:"], None, steps=10, port=port)
                except (AssertionError, IndexError) as e:
                    print(f"  (could not read that: {e or 'it needs two numbers'})")
                    continue
                (text,) = filled([text], seen["value"].tolist())
                if not bool(seen.get("go", torch.ones(1))[0]):  # the gate is shut: nothing to compute, and the model is as it came
                    (plain,) = j.say([line + "\nAnswer:"], None, steps=40)
                    print(f"  nothing to compute (the gate stayed shut). Qwen, untouched:{plain}", flush=True)
                    continue
                r = seen["route"][0].tolist()
                t, value, pos, used, mask = lm.Language.tokens(j, [line + "\nAnswer:"])
                j.corrections(False)
                (plain,) = j.say([line + "\nAnswer:"], None, steps=12)
                j.corrections(True)
                print(f"  chosen from the hidden state at layer {j.at}: {int(value[0, r[1]])} {OPS[r[2]]} {int(value[0, r[0]])}\n"
                      f"  the machine: {int(seen['value'][0])}   ({port.chip.checked - before:,} tokens, every one the model's own)\n"
                      f"  Qwen, with that written into layer {j.at}:{text}\n"
                      f"  Qwen untouched, for comparison:{plain}", flush=True)
