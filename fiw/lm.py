"""A real language model says what the organ should compute.  Design: docs/design-lm.md.

    python -m fiw.lm --seed 1

Qwen3-0.6B, frozen, in float16, reads a question in English.  Fixed code reads the
numbers off the digit tokens.  A small learned head on the model's hidden states
points at two of the numbers and picks one of the organ's eight results.  The adapter
and the organ, in float32, do the arithmetic.  Trained on answers only.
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

from fiw import organ
from fiw.compose import Frozen
from fiw.compose3 import alu
from fiw.reflex import DEVICE

PATH = "/lm-snapshot"
OPS = organ.OPS
K = len(OPS)
M = 1 << 16
SLOTS = 4                                       # numbers in a question, in the order they appear
LAYERS = (7, 14, 21, 28)                        # the depths the head reads
DIGIT0 = 15                                     # Qwen's token for "0"; the ten digits are consecutive
EITHER = {"add", "and", "or", "xor", "mul", "eq"}

# Each phrasing: the text, and which of {a}, {b} is N in "N op IN".
ASKED = {
    "add": [("What is {a} plus {b}?", "a"), ("Add {a} and {b}.", "a"), ("Compute {a} + {b}.", "a"),
            ("What is the sum of {a} and {b}?", "a"), ("{a} added to {b} is what?", "a")],
    "and": [("What is the bitwise AND of {a} and {b}?", "a"), ("Compute {a} AND {b}.", "a"), ("Compute {a} & {b}.", "a"),
            ("AND the bits of {a} with the bits of {b}.", "a"), ("What is {a} bitwise-and {b}?", "a")],
    "or": [("What is the bitwise OR of {a} and {b}?", "a"), ("Compute {a} OR {b}.", "a"), ("Compute {a} | {b}.", "a"),
           ("OR the bits of {a} with the bits of {b}.", "a"), ("What is {a} bitwise-or {b}?", "a")],
    "xor": [("What is the bitwise XOR of {a} and {b}?", "a"), ("Compute {a} XOR {b}.", "a"), ("Compute {a} ^ {b}.", "a"),
            ("XOR the bits of {a} with the bits of {b}.", "a"), ("What is {a} exclusive-or {b}?", "a")],
    "mul": [("What is {a} times {b}?", "a"), ("Multiply {a} by {b}.", "a"), ("Compute {a} * {b}.", "a"),
            ("What is the product of {a} and {b}?", "a"), ("{a} multiplied by {b} is what?", "a")],
    "eq": [("Is {a} equal to {b}?", "a"), ("Does {a} equal {b}?", "a"), ("Compute {a} == {b}.", "a"),
           ("Are {a} and {b} the same number?", "a")],
    "lt": [("As signed numbers, is {a} less than {b}?", "a"), ("As signed numbers, is {a} greater than {b}?", "b"),
           ("Signed compare: {a} < {b}?", "a"), ("Signed compare: {a} > {b}?", "b"),
           ("Treating both as signed, is {a} below {b}?", "a"), ("Treating both as signed, is {a} above {b}?", "b")],
    "ult": [("As unsigned numbers, is {a} less than {b}?", "a"), ("As unsigned numbers, is {a} greater than {b}?", "b"),
            ("Unsigned compare: {a} < {b}?", "a"), ("Unsigned compare: {a} > {b}?", "b"),
            ("Treating both as unsigned, is {a} below {b}?", "a"), ("Treating both as unsigned, is {a} above {b}?", "b")],
}
HELD = {
    "add": [("Find the total of {a} and {b}.", "a"), ("If you add {b} to {a}, what do you get?", "a")],
    "and": [("Which bits are set in both {a} and {b}?", "a"), ("Take {a} and mask it with {b} using AND.", "a")],
    "or": [("Which bits are set in {a} or in {b} or in both?", "a"), ("Combine {a} and {b} with a bitwise OR.", "a")],
    "xor": [("Which bits differ between {a} and {b}?", "a"), ("Combine {a} and {b} with a bitwise XOR.", "a")],
    "mul": [("What do you get if you multiply {b} and {a}?", "a"), ("Find {a} multiplied {b} times.", "a")],
    "eq": [("Is {a} identical to {b}?", "a"), ("Do {a} and {b} match exactly?", "a")],
    "lt": [("As signed numbers, is {a} smaller than {b}?", "a"), ("As signed numbers, is {a} bigger than {b}?", "b"),
           ("Signed: does {a} exceed {b}?", "b")],
    "ult": [("As unsigned numbers, is {a} smaller than {b}?", "a"), ("As unsigned numbers, is {a} bigger than {b}?", "b"),
            ("Unsigned: does {a} exceed {b}?", "b")],
}
# More phrasings to train on (--wide).  None uses the held-out phrasings' own words: differ, exceed, match,
# identical, mask, total, combine, "set in", bigger, smaller.
MORE = {
    "add": [("{a} + {b} = ?", "a"), ("Sum {a} and {b}.", "a"), ("How much is {a} and {b} together?", "a"), ("Increase {a} by {b}.", "a"),
            ("Calculate {a} plus {b}.", "a"), ("{a} and {b} added up make what?", "a"), ("Give me {a} + {b}.", "a"),
            ("What does {a} plus {b} come to?", "a")],
    "and": [("{a} & {b} = ?", "a"), ("Calculate the bitwise AND of {a} and {b}.", "a"),
            ("Keep only the bits that are on in {a} and also on in {b}.", "a"), ("Which bits are on in {a} and on in {b} at once?", "a"),
            ("Bitwise conjunction of {a} and {b}?", "a"), ("Give me {a} AND {b}.", "a"), ("Intersect the bits of {a} and {b}.", "a")],
    "or": [("{a} | {b} = ?", "a"), ("Calculate the bitwise OR of {a} and {b}.", "a"),
           ("Turn on every bit that is on in {a} or on in {b}.", "a"), ("Which bits are on in at least one of {a} and {b}?", "a"),
           ("Bitwise disjunction of {a} and {b}?", "a"), ("Give me {a} OR {b}.", "a"), ("Take the union of the bits of {a} and {b}.", "a")],
    "xor": [("{a} ^ {b} = ?", "a"), ("Calculate the bitwise XOR of {a} and {b}.", "a"),
            ("Which bits are on in exactly one of {a} and {b}?", "a"), ("Flip the bits of {a} wherever {b} has a bit on.", "a"),
            ("Bitwise exclusive OR of {a} and {b}?", "a"), ("Give me {a} XOR {b}.", "a"),
            ("Mark each bit where {a} and {b} are not alike.", "a")],
    "mul": [("{a} * {b} = ?", "a"), ("{a} x {b} = ?", "a"), ("Calculate {a} times {b}.", "a"), ("How much is {a} lots of {b}?", "a"),
            ("Give me the product of {a} and {b}.", "a"), ("Scale {a} by a factor of {b}.", "a"),
            ("What does {a} times {b} come to?", "a")],
    "eq": [("{a} == {b}?", "a"), ("Is {a} the same as {b}?", "a"), ("Are {a} and {b} equal?", "a"),
           ("True or false: {a} equals {b}.", "a"), ("Is it true that {a} = {b}?", "a"),
           ("Do {a} and {b} have the same value?", "a"), ("Check whether {a} is {b}.", "a")],
}
for _word, _op in (("signed", "lt"), ("unsigned", "ult")):
    MORE[_op] = [(f"As {_word} numbers, is {{a}} lower than {{b}}?", "a"), (f"As {_word} numbers, is {{a}} higher than {{b}}?", "b"),
                 (f"{_word.capitalize()}: is {{a}} < {{b}}?", "a"), (f"{_word.capitalize()}: is {{a}} > {{b}}?", "b"),
                 (f"{_word.capitalize()}: does {{a}} come before {{b}}?", "a"), (f"{_word.capitalize()}: does {{a}} come after {{b}}?", "b"),
                 (f"With {_word} numbers, is {{b}} more than {{a}}?", "a"), (f"With {_word} numbers, is {{b}} less than {{a}}?", "b"),
                 (f"{_word.capitalize()}: is {{a}} larger than {{b}}?", "b")]
WIDE = {op: ASKED[op] + MORE[op] for op in ASKED}
BESIDE = {False: (["Ticket {d} is closed. ", "There are {d} items in stock. ", "Ignore the number {d}. ", "Room {d}, shelf {e}. ",
                   "Page {d} of the manual. "], [" (Asked by user {d}.)", " Reply before {d}."]),
          True: (["Order {d} has shipped. ", "The year was {d}. ", "Box {d} and box {e} are empty. "], [" (Reference {d}.)"])}


def questions(n: int, rng: np.random.Generator, held: bool = False, wide: bool = False) -> dict:
    """n questions in English.  `held` uses the phrasings (and the sentences beside them) never trained on."""
    asked, (before, after) = (HELD if held else WIDE if wide else ASKED), BESIDE[held]
    op = rng.integers(0, K, n)
    ab = rng.integers(0, M, (n, 2))
    how = rng.random(n)
    ab[how < 0.3] = rng.integers(0, 300, (int((how < 0.3).sum()), 2))
    ab[how > 0.85] = rng.integers(0, 4, (int((how > 0.85).sum()), 2))
    same = (op == OPS.index("eq")) & (rng.random(n) < 0.5)
    ab[same, 1] = ab[same, 0]
    text, nums, used = [], np.zeros((n, SLOTS), dtype=np.int64), np.zeros((n, SLOTS), dtype=bool)
    n_slot, in_slot, answer = (np.zeros(n, dtype=np.int64) for _ in range(3))
    for i in range(n):
        ask, is_n = asked[OPS[op[i]]][rng.integers(len(asked[OPS[op[i]]]))]
        t = (before[rng.integers(len(before))] if rng.random() < 0.4 else "") + ask
        if "{e}" not in t and rng.random() < 0.2:
            t += after[rng.integers(len(after))].replace("{d}", "{e}" if "{d}" in t else "{d}")
        order = re.findall(r"\{(\w)\}", t)
        value = {"a": int(ab[i, 0]), "b": int(ab[i, 1]), "d": int(rng.integers(0, M)), "e": int(rng.integers(0, 1000))}
        text.append(t.format(**value) + "\nAnswer:")
        for s, name in enumerate(order):
            nums[i, s], used[i, s] = value[name], True
        n_slot[i], in_slot[i] = order.index(is_n), order.index("b" if is_n == "a" else "a")
        answer[i] = organ.truth(OPS[op[i]], np.array(nums[i, in_slot[i]]), np.array(nums[i, n_slot[i]]))
    return {"text": text, "nums": nums, "used": used, "op": op, "n_slot": n_slot, "in_slot": in_slot, "answer": answer}


class LowRank(nn.Module):
    """A frozen linear layer plus a small learned correction (LoRA, Hu et al. 2021)."""

    def __init__(self, base: nn.Linear, rank: int, scale: float = 2.0):
        super().__init__()
        self.base, self.scale = base, scale
        self.down = nn.Parameter(torch.randn(rank, base.in_features) / base.in_features ** 0.5)
        self.up = nn.Parameter(torch.zeros(base.out_features, rank))

    def forward(self, x):
        return self.base(x) + self.scale * F.linear(F.linear(x, self.down.to(x.dtype)), self.up.to(x.dtype))


class Language:
    """The language model and the fixed code that reads numbers off its digit tokens.

    Frozen and in float16; or, with `rank`, its attention layers get a learned low-rank
    correction and it runs in bfloat16 over float32 weights."""

    def __init__(self, rank: int = 0, blind: bool = False, slots: int = SLOTS):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(PATH)
        self.rank, self.blind, self.slots = rank, blind, slots
        (self.place,) = self.tok.encode("#")                    # what the model sees for a number when blind
        from transformers import AutoConfig
        newer = "3_5" in AutoConfig.from_pretrained(PATH).model_type           # Qwen3.5 is made for bfloat16
        half = (torch.bfloat16 if newer else torch.float16) if DEVICE.type == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(PATH, dtype=torch.float32 if rank else half).to(DEVICE).eval()
        self.parameters = sum(p.numel() for p in self.model.parameters())
        self.size, depth = self.model.config.hidden_size, len(self.model.model.layers)
        self.layers = tuple(depth * k // 4 for k in (1, 2, 3, 4))               # the depths the head reads: quarters
        self.learned = []
        for p in self.model.parameters():
            p.requires_grad_(False)
        if rank:
            for layer in self.model.model.layers:
                if not hasattr(layer, "self_attn"):                     # Qwen3.5's running-state layers: left as they are
                    continue
                for name in ("q_proj", "v_proj"):
                    wrapped = LowRank(getattr(layer.self_attn, name), rank).to(DEVICE)
                    setattr(layer.self_attn, name, wrapped)
                    self.learned += [wrapped.down, wrapped.up]

    def tokens(self, texts: list[str]):
        """The tokens the model will see (with # for numbers when blind), and each number's value and place."""
        t = self.tok(texts, return_tensors="pt", padding=True, padding_side="right").to(DEVICE)
        ids, mask = t["input_ids"], t["attention_mask"].bool()
        b, length = ids.shape
        digit = mask & (ids >= DIGIT0) & (ids < DIGIT0 + 10)
        value, pos = (torch.zeros(b, self.slots + 1, dtype=torch.int64, device=DEVICE) for _ in range(2))
        used = torch.zeros(b, self.slots + 1, dtype=torch.bool, device=DEVICE)
        now, slot = torch.zeros(b, dtype=torch.int64, device=DEVICE), torch.full((b,), -1, device=DEVICE)
        rows = torch.arange(b, device=DEVICE)
        for p in range(length):                                 # left to right: ten times what is held, plus the digit
            d = digit[:, p]
            slot = slot + (d & ~(digit[:, p - 1] if p else torch.zeros_like(d))).long()
            now = torch.where(d, now * 10 + ids[:, p] - DIGIT0, torch.zeros_like(now))
            to = torch.where(d, slot, torch.full_like(slot, self.slots)).clamp(max=self.slots)
            value[rows, to], pos[rows, to], used[rows, to] = now, p, True
        assert int(slot.max()) < self.slots, "more numbers than slots"
        if self.blind:                                          # each number becomes one "#": only the wording is left
            first = digit & ~F.pad(digit[:, :-1], (1, 0))
            keep = mask & (~digit | first)
            order = torch.sort((~keep).long(), dim=1, stable=True).indices
            ids, mask = torch.where(first, self.place, ids).gather(1, order), keep.gather(1, order)
            ids, mask = ids[:, :int(mask.sum(1).max())], mask[:, :int(mask.sum(1).max())]
            at = ((ids == self.place) & mask).nonzero()
            pos[at[:, 0], (((ids == self.place) & mask).long().cumsum(1) - 1)[at[:, 0], at[:, 1]]] = at[:, 1]
            t = {"input_ids": ids.masked_fill(~mask, self.tok.pad_token_id), "attention_mask": mask.long()}
        return t, value, pos, used, mask

    def features(self, texts: list[str]) -> dict:
        """Hidden states at the last token (e) and at each number's last digit (keys), and the numbers' values."""
        t, value, pos, used, mask = self.tokens(texts)
        rows = torch.arange(mask.shape[0], device=DEVICE)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(self.rank)):
            hs = self.model.model(**t, output_hidden_states=True).hidden_states       # the layers, without the vocabulary scores
        h = torch.stack([hs[i] for i in self.layers], 2)             # (b, length, depths, 1024)
        return {"e": h[rows, mask.sum(1) - 1], "keys": h[rows.unsqueeze(1), pos[:, :self.slots]],
                "value": value[:, :self.slots], "used": used[:, :self.slots]}

    @torch.no_grad()
    def read(self, texts: list[str], batch: int = 512) -> dict:
        if not self.blind:
            parts = [self.features(texts[lo:lo + batch]) for lo in range(0, len(texts), batch)]
            return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
        # Blind, the model sees the same tokens for the same wording: run each wording once.
        t, value, pos, used, mask = self.tokens(texts)
        wording, which = torch.unique(t["input_ids"], dim=0, return_inverse=True)
        one = torch.zeros(len(wording), dtype=torch.int64, device=DEVICE).scatter_(0, which, torch.arange(len(texts), device=DEVICE))
        length = mask[one].sum(1)
        e = torch.zeros(len(wording), len(self.layers), self.size, dtype=torch.float16, device=DEVICE)
        keys = torch.zeros(len(wording), self.slots, len(self.layers), self.size, dtype=torch.float16, device=DEVICE)
        order, start = length.argsort(), time.time()
        step = 32 if DEVICE.type != "cuda" else batch if self.size < 1500 else 48      # a large model: fewer at once
        for lo in range(0, len(wording), step):
            rows = order[lo:lo + step]
            n = int(length[rows].max())
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(self.rank)):
                hs = self.model.model(input_ids=wording[rows, :n], attention_mask=mask[one[rows], :n].long(),
                                      output_hidden_states=True).hidden_states
            h = torch.stack([hs[i] for i in self.layers], 2)
            r = torch.arange(len(rows), device=DEVICE)
            e[rows], keys[rows] = h[r, length[rows] - 1].half(), h[r.unsqueeze(1), pos[one[rows], :self.slots]].half()
            if DEVICE.type != "cuda" and (lo // step) % 10 == 9:
                print(f"  read {lo + step:,} of {len(wording):,} wordings, {time.time() - start:.0f}s", flush=True)
        return {"e": e[which], "keys": keys[which], "value": value[:, :self.slots], "used": used[:, :self.slots]}


class Head(nn.Module):
    """The learned part: from the hidden states, which two numbers and which result.  It never computes."""

    def __init__(self, width: int = 256, size: int = 1024):
        super().__init__()
        self.width = width
        d = len(LAYERS) * size
        self.norm = nn.LayerNorm(size)
        self.ask = nn.Sequential(nn.Linear(d, width), nn.GELU(), nn.Linear(width, 2 * width))
        self.key = nn.Linear(d, width)
        self.pick = nn.Sequential(nn.Linear(d, width), nn.GELU(), nn.Linear(width, K))
        self.organ, self.adapter = Frozen(organ.compile_organ()).float(), Frozen(organ.compile_adapter()).float()
        self.flat = 1.0

    def choices(self, batch):
        """Scores (b, 2, SLOTS) for IN and N, and (b, K) for the result."""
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
    def answer(self, batch, rounded: bool = True):
        """Three choices, made once; then the adapter and the organ, in float32."""
        s, p = self.choices(batch)
        route = torch.stack([s[:, 0].argmax(-1), s[:, 1].argmax(-1), p.argmax(-1)], 1)
        have = self.adapter(batch["value"].float().unsqueeze(-1))               # (b, SLOTS, 17): value and bits
        rows = torch.arange(route.shape[0], device=route.device)
        y = self.organ(torch.cat([have[rows, route[:, 0]], have[rows, route[:, 1]]], -1))[rows, route[:, 2]]
        return (y.round().long() if rounded else y), route


@torch.no_grad()
def measure(head: Head, batch: dict, q: dict) -> dict:
    head.eval()
    got, route = (t.cpu().numpy() for t in head.answer(batch))
    head.train()
    ok = got == q["answer"]
    exact = (route[:, 0] == q["in_slot"]) & (route[:, 1] == q["n_slot"])
    swapped = (route[:, 0] == q["n_slot"]) & (route[:, 1] == q["in_slot"]) & np.isin(q["op"], [OPS.index(o) for o in EITHER])
    spelled = (route[:, 2] == q["op"]) & (exact | swapped)
    return {"right": float(ok.mean()), "as_spelled_out": float((ok & spelled).sum() / max(ok.sum(), 1)),
            "by_operation": {o: float(ok[q["op"] == k].mean()) for k, o in enumerate(OPS)},
            "spelled_by_operation": {o: float(spelled[q["op"] == k].mean()) for k, o in enumerate(OPS)}}


def train(seed: int, steps: int, pool: int, batch: int, lr: float, every: int, flat: float, wide: bool = False,
          rank: int = 0, blind: bool = False) -> dict:
    """With rank 0 the language model is frozen and its hidden states are kept; otherwise its layers learn too."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    start = time.time()
    language = Language(rank, blind)
    with_answer = lambda feats, q: {**feats, "answer": torch.as_tensor(q["answer"]).to(DEVICE)}
    tests = {name: questions(10_000, rng, held, wide) for name, held in (("seen", False), ("held", True))}
    score = lambda head, name, n=10_000: measure(head, language.read(tests[name]["text"][:n]), {k: v[:n] for k, v in tests[name].items()})
    q = questions(pool, rng, False, wide)
    kept = None if rank else with_answer(language.read(q["text"]), q)
    answers = torch.as_tensor(q["answer"]).to(DEVICE)
    print(f"language model: {language.parameters:,} parameters; ready in {time.time() - start:.0f}s", flush=True)
    head = Head(size=language.size).to(DEVICE)
    learned = sum(p.numel() for p in head.parameters()) + sum(p.numel() for p in language.learned)
    opt = torch.optim.AdamW([{"params": head.parameters(), "lr": lr, "weight_decay": 0.01},
                             {"params": language.learned, "lr": lr / 5, "weight_decay": 0.0}])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [lr, lr / 5], total_steps=steps, pct_start=0.1)
    curve, start = [], time.time()
    for step in range(1, steps + 1):
        head.flat = min(1.0, flat + (1.0 - flat) * max(0.0, step / steps - 0.5) / 0.3)
        rows = torch.randint(0, pool, (batch,), device=DEVICE)
        if rank:
            feats = language.features([q["text"][i] for i in rows.tolist()])
            loss = head.loss({**feats, "answer": answers[rows]})
        else:
            loss = head.loss({k: v[rows] for k, v in kept.items()})
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(list(head.parameters()) + language.learned, 1.0)
        opt.step()
        sched.step()
        if step % every == 0 or step == steps:
            s, h = score(head, "seen", 3000), score(head, "held", 3000)
            curve.append({"step": step, "loss": float(loss), "seen": s["right"], "held": h["right"]})
            print(f"seed {seed} step {step:5d} {time.time() - start:4.0f}s loss {float(loss):8.4f}  trained phrasings {s['right']:.4f} "
                  f"(spelled out {s['as_spelled_out']:.3f})  held-out phrasings {h['right']:.4f} (spelled out {h['as_spelled_out']:.3f})", flush=True)
    seconds = round(time.time() - start, 1)
    os.makedirs("/work/out/lm", exist_ok=True)
    torch.save({"head": head.state_dict(), "low_rank": [p.detach().cpu() for p in language.learned], "rank": rank, "blind": blind},
               f"/work/out/lm/weights-seed{seed}{'-wide' if wide else ''}{'-blind' if blind else ''}-rank{rank}.pt")
    return {"seed": seed, "steps": steps, "pool": pool, "flat": flat, "wide": wide, "rank": rank, "blind": blind,
            "language_model_parameters": language.parameters, "learned_parameters": learned, "train_seconds": seconds,
            "final": {"seen": score(head, "seen"), "held": score(head, "held")}, "curve": curve}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--pool", type=int, default=30_000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--every", type=int, default=250)
    ap.add_argument("--flat", type=float, default=0.5)
    ap.add_argument("--wide", action="store_true", help="train on about three times as many phrasings")
    ap.add_argument("--blind", action="store_true", help="the language model sees # for every number")
    ap.add_argument("--rank", type=int, default=0, help="let the language model's layers learn, with corrections of this rank")
    args = ap.parse_args()
    result = train(args.seed, args.steps, args.pool, args.batch, args.lr, args.every, args.flat, args.wide, args.rank, args.blind)
    os.makedirs("/work/out/lm", exist_ok=True)
    with open(f"/work/out/lm/head-seed{args.seed}-steps{args.steps}{'-wide' if args.wide else ''}{'-blind' if args.blind else ''}-rank{args.rank}.json", "w") as f:
        json.dump(result, f, indent=1)
    print(json.dumps({k: v for k, v in result.items() if k != "curve"}, indent=1))
