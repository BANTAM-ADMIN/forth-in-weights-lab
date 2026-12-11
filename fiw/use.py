"""The language model using a computed result.  Design: docs/design-use.md.

    python -m fiw.use --router /work/out/lm/weights-seed2-wide-blind-rank8.pt

The router (fiw/lm.py, blind, already trained) chooses what the organ computes.  The
value is written into the middle of a second copy of Qwen3-0.6B, the speaker, which
sees "#" for every number.  The speaker's later layers and its ordinary output layer
then say the result, or something that follows from it.  Nothing at the output is
forced.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fiw import lm, organ
from fiw.compose import Frozen
from fiw.reflex import DEVICE

INJECT = 14                                     # the value is written after this many of the 28 layers
TASKS = [("", "digits"), (" Is the result even or odd?", "parity"), (" How many digits does the result have?", "count"),
         (" What is the last digit of the result?", "last"), (" Is the result more than {w}?", "size")]
WORDS = {"one hundred": 100, "one thousand": 1000, "ten thousand": 10_000, "thirty thousand": 30_000}


def said(value: int, task: str, threshold: int) -> str:
    """What the speaker should say."""
    value = int(value)
    return " " + {"digits": str(value), "parity": "odd" if value % 2 else "even", "count": str(len(str(value))),
                  "last": str(value % 10), "size": "yes" if value > threshold else "no"}[task]


def questions(n: int, rng: np.random.Generator, held: bool = False) -> dict:
    """Single-operation questions with a numeric result (fiw/lm.py), each followed by one of the TASKS."""
    base = lm.questions(2 * n + 50, rng, held, wide=not held)
    rows = np.flatnonzero(base["op"] < 5)[:n]
    q = {k: ([v[i] for i in rows] if isinstance(v, list) else v[rows]) for k, v in base.items()}
    q["task"] = rng.integers(0, len(TASKS), n)
    words = list(WORDS)
    pick = rng.integers(0, len(words), n)
    q["threshold"] = np.array([WORDS[words[i]] for i in pick])
    q["base"] = q["text"]                                       # what the router reads: the question alone
    q["text"] = [t.replace("\nAnswer:", TASKS[k][0].format(w=words[w]) + "\nAnswer:") for t, k, w in zip(q["text"], q["task"], pick)]
    return q


def expected(q: dict, value=None) -> list[str]:
    value = q["answer"] if value is None else value
    return [said(v, TASKS[t][1], th) for v, t, th in zip(value, q["task"], q["threshold"])]


class Speaker(nn.Module):
    def __init__(self, rank: int = 8):
        super().__init__()
        self.language = lm.Language(rank, blind=True)
        self.write = nn.Linear(66, 1024)
        nn.init.normal_(self.write.weight, std=0.02)
        self.adapter, self.decimal = Frozen(organ.compile_adapter()).float(), Frozen(organ.compile_decimal()).float()
        self.pending = None
        self.language.model.model.layers[INJECT - 1].register_forward_hook(self.hook)
        (self.end,) = self.language.tok.encode("\n")

    def vector(self, value: torch.Tensor) -> torch.Tensor:
        """A value as what is written: its decimal digits and its bits, through the learned map."""
        digits = F.one_hot(self.decimal(value.unsqueeze(-1)).round().long().clamp(0, 9), 10).float().flatten(1)
        return self.write(torch.cat([digits, self.adapter(value.unsqueeze(-1))[:, 1:]], -1))

    def hook(self, module, args, out):
        if self.pending is None:
            return None
        where, vec = self.pending
        h = (out[0] if isinstance(out, tuple) else out).clone()
        rows = torch.arange(h.shape[0], device=h.device)
        h[rows, where] = h[rows, where] + vec.to(h.dtype)
        return (h, *out[1:]) if isinstance(out, tuple) else h

    def run(self, ids, mask, where, vec):
        """The model's last hidden states, with `vec` written at position `where` after layer INJECT."""
        self.pending = None if vec is None else (where, vec)
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(self.language.rank)):
                return self.language.model.model(input_ids=ids, attention_mask=mask).last_hidden_state
        finally:
            self.pending = None

    def logits(self, hidden):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(self.language.rank)):
            return self.language.model.lm_head(hidden).float()

    def laid_out(self, texts, extra: int):
        t, *_ = self.language.tokens(texts)
        ids, mask = t["input_ids"], t["attention_mask"]
        length = mask.sum(1)
        pad = torch.full((ids.shape[0], extra), self.language.tok.pad_token_id, device=DEVICE)
        return torch.cat([ids, pad], 1), torch.cat([mask, torch.zeros_like(pad)], 1), length

    def loss(self, texts: list[str], value: torch.Tensor, targets: list[str]) -> torch.Tensor:
        """Ordinary next-token training on the answer, with the value written in."""
        want = [self.language.tok.encode(t) + [self.end] for t in targets]
        steps = max(len(w) for w in want)
        ids, mask, length = self.laid_out(texts, steps)
        labels = torch.full_like(ids, -100)
        for i, w in enumerate(want):
            at = int(length[i])
            ids[i, at:at + len(w)], mask[i, at:at + len(w)] = torch.tensor(w, device=DEVICE), 1
            labels[i, at - 1:at - 1 + len(w)] = torch.tensor(w, device=DEVICE)           # each position predicts the next token
        hidden = self.run(ids, mask, length - 1, self.vector(value))
        keep = labels >= 0
        return F.cross_entropy(self.logits(hidden[keep]), labels[keep])

    @torch.no_grad()
    def say(self, texts: list[str], value: torch.Tensor | None, steps: int = 8) -> list[str]:
        """Greedy, token by token, through the model's own output layer."""
        ids, mask, length = self.laid_out(texts, steps)
        rows = torch.arange(ids.shape[0], device=DEVICE)
        vec = None if value is None else self.vector(value)
        new = []
        for j in range(steps):
            hidden = self.run(ids, mask, length - 1, vec)
            new.append(self.logits(hidden[rows, length - 1 + j]).argmax(-1))
            ids[rows, length + j], mask[rows, length + j] = new[-1], 1
        out = []
        for row in torch.stack(new, 1).tolist():
            out.append(self.language.tok.decode(row[:row.index(self.end)] if self.end in row else row))
        return out


@torch.no_grad()
def measure(speaker: Speaker, q: dict, value: torch.Tensor, batch: int = 256) -> dict:
    """Right; following a swapped value; and with nothing written."""
    speaker.eval()
    n = len(q["text"])
    swap = torch.roll(value, 1)
    own, swapped, none = [], [], []
    for lo in range(0, n, batch):
        part = q["text"][lo:lo + batch]
        own += speaker.say(part, value[lo:lo + batch])
        swapped += speaker.say(part, swap[lo:lo + batch])
        none += speaker.say(part, None)
    speaker.train()
    want, want_swapped = expected(q), expected(q, swap.round().long().tolist())
    ok = np.array([a == b for a, b in zip(own, want)])
    differs = np.array([a != b for a, b in zip(want, want_swapped)])
    follows = np.array([a == b for a, b in zip(swapped, want_swapped)])
    blind = np.array([a == b for a, b in zip(none, want)])
    names = [TASKS[t][1] for t in q["task"]]
    by = lambda arr, sel=None: {name: float(arr[[i for i, x in enumerate(names) if x == name and (sel is None or sel[i])]].mean())
                                for _, name in TASKS}
    return {"right": float(ok.mean()), "right_by_task": by(ok), "swap_follows_the_written_value": by(follows, differs),
            "nothing_written": by(blind), "router_value_right": float((value.round().long().cpu().numpy() == q["answer"]).mean())}


def train(seed: int, router: str, steps: int, pool: int, batch: int, lr: float, every: int, rank: int) -> dict:
    from fiw import say
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    route = say.load(router)
    sets = {"train": questions(pool, rng), "seen": questions(2000, rng), "held": questions(2000, rng, held=True)}
    values = {}
    for name, q in sets.items():                                # the router and the organ, once: the values to be written
        values[name] = torch.cat([route.head.answer(route.language.read(q["base"][lo:lo + 512]), rounded=False)[0]
                                  for lo in range(0, len(q["base"]), 512)])
    del route
    torch.cuda.empty_cache()
    print(f"router's value right: train {float((values['train'].round().long().cpu().numpy() == sets['train']['answer']).mean()):.4f}  "
          f"held-out phrasings {float((values['held'].round().long().cpu().numpy() == sets['held']['answer']).mean()):.4f}", flush=True)
    speaker = Speaker(rank).to(DEVICE)
    q, targets = sets["train"], expected(sets["train"], values["train"].round().long().tolist())
    learned = sum(p.numel() for p in speaker.write.parameters()) + sum(p.numel() for p in speaker.language.learned)
    opt = torch.optim.AdamW([{"params": speaker.write.parameters(), "lr": lr}, {"params": speaker.language.learned, "lr": lr / 3}],
                            weight_decay=0.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [lr, lr / 3], total_steps=steps, pct_start=0.1)
    curve, start = [], time.time()
    for step in range(1, steps + 1):
        rows = torch.randint(0, pool, (batch,)).tolist()
        loss = speaker.loss([q["text"][i] for i in rows], values["train"][rows], [targets[i] for i in rows])
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(list(speaker.write.parameters()) + speaker.language.learned, 1.0)
        opt.step()
        sched.step()
        if step % every == 0 or step == steps:
            m = measure(speaker, {k: v[:500] for k, v in sets["seen"].items()}, values["seen"][:500])
            curve.append({"step": step, "loss": float(loss), "right": m["right"]})
            print(f"seed {seed} step {step:5d} {time.time() - start:4.0f}s loss {float(loss):7.4f}  right {m['right']:.3f}  "
                  + "  ".join(f"{k} {v:.2f}" for k, v in m["right_by_task"].items()), flush=True)
    seconds = round(time.time() - start, 1)
    os.makedirs("/work/out/lm", exist_ok=True)
    torch.save({"write": speaker.write.state_dict(), "low_rank": [p.detach().cpu() for p in speaker.language.learned], "rank": rank},
               f"/work/out/lm/speaker-seed{seed}.pt")
    return {"seed": seed, "steps": steps, "pool": pool, "rank": rank, "learned_parameters": learned, "train_seconds": seconds,
            "final": {name: measure(speaker, sets[name], values[name]) for name in ("seen", "held")}, "curve": curve}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--router", required=True)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--pool", type=int, default=30_000)
    ap.add_argument("--batch", type=int, default=96)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--every", type=int, default=300)
    ap.add_argument("--rank", type=int, default=8)
    args = ap.parse_args()
    result = train(args.seed, args.router, args.steps, args.pool, args.batch, args.lr, args.every, args.rank)
    with open(f"/work/out/lm/use-seed{args.seed}-steps{args.steps}.json", "w") as f:
        json.dump(result, f, indent=1)
    print(json.dumps({k: v for k, v in result.items() if k != "curve"}, indent=1))
