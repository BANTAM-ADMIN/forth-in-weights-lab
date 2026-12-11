"""The whole path: a question in English in, the answer as tokens out.

    python -m fiw.say --weights /work/out/lm/weights-seed1-wide-blind-rank8.pt "What is 40112 times 37?"
    python -m fiw.say --weights ... --check 5000

The language model chooses the route (fiw/lm.py).  The adapter and organ compute the
value.  A fixed circuit turns the value into decimal digits.  Each digit is then
written into the model's last hidden state along that digit token's own direction, so
the model's own output layer says it.  The model's layers do not work on the result.
"""
import argparse

import numpy as np
import torch

from fiw import lm, organ
from fiw.compose import Frozen


class Asker:
    def __init__(self, language: lm.Language, head: lm.Head, strength: float = 1000.0):
        self.language, self.head, self.strength = language, head.eval(), strength
        self.decimal = Frozen(organ.compile_decimal()).float().to(lm.DEVICE)
        self.out = language.model.lm_head.weight.detach().float()       # (tokens, 1024): the output layer
        tok = language.tok
        (self.space,), self.stop = tok.encode(" "), tok.eos_token_id
        self.words = {name: tok.encode(" " + name)[0] for name in ("yes", "no")}
        assert all(len(tok.encode(" " + name)) == 1 for name in self.words)
        self.writes = self.directions(sorted({self.space, self.stop, *self.words.values(), *range(lm.DIGIT0, lm.DIGIT0 + 10)}))

    def directions(self, tokens: list[int]) -> dict[int, torch.Tensor]:
        """For each token, the direction that makes the output layer say it.

        A token's own row is not always enough (a look-alike token with a longer row can win),
        so each direction starts as the row and is adjusted against the whole output layer.  Fixed
        once from the model's weights; nothing here is trained on questions."""
        want = torch.tensor(tokens, device=lm.DEVICE)
        with torch.enable_grad():
            d = self.out[want].clone().requires_grad_(True)
            opt = torch.optim.Adam([d], lr=0.01)
            for _ in range(200):
                loss = torch.nn.functional.cross_entropy(30 * torch.nn.functional.normalize(d, dim=-1) @ self.out.T, want)
                opt.zero_grad()
                loss.backward()
                opt.step()
        return dict(zip(tokens, torch.nn.functional.normalize(d.detach(), dim=-1)))

    def through_output_layer(self, state: torch.Tensor, token: torch.Tensor) -> torch.Tensor:
        """Write each token's direction into a last hidden state; return what the output layer then says."""
        written = state.float() + self.strength * torch.stack([self.writes[t] for t in token.tolist()])
        return (written @ self.out.T).argmax(-1)

    @torch.no_grad()
    def ask(self, texts: list[str], batch: int = 256) -> list[str]:
        said = []
        for lo in range(0, len(texts), batch):
            part = texts[lo:lo + batch]
            value, route = self.head.answer(self.language.read(part), rounded=False)
            digits = self.decimal(value.unsqueeze(-1)).round().long()           # (b, 5), highest first
            plan = []                                                           # the tokens to write, a row a question
            for d, v, k in zip(digits.tolist(), value.tolist(), route[:, 2].tolist()):
                if k >= 5:                                                      # eq, lt, ult: a yes or a no
                    plan.append([self.words["yes" if round(v) else "no"], self.stop])
                else:
                    first = next((i for i, x in enumerate(d) if x), 4)          # no leading zeros
                    plan.append([self.space] + [lm.DIGIT0 + x for x in d[first:]] + [self.stop])
            steps = max(len(p) for p in plan)
            plan = torch.tensor([p + [self.stop] * (steps - len(p)) for p in plan], device=lm.DEVICE)
            t = self.language.tok(part, return_tensors="pt", padding=True, padding_side="left").to(lm.DEVICE)
            ids, mask = t["input_ids"], t["attention_mask"]
            new = []
            for step in range(steps):                                           # the model runs; its last state is written to
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(self.language.rank)):
                    state = self.language.model.model(input_ids=ids, attention_mask=mask).last_hidden_state[:, -1]
                new.append(self.through_output_layer(state, plan[:, step]))
                ids, mask = torch.cat([ids, new[-1].unsqueeze(1)], 1), torch.cat([mask, torch.ones_like(mask[:, :1])], 1)
            for row in torch.stack(new, 1).tolist():
                said.append(self.language.tok.decode(row[:row.index(self.stop)] if self.stop in row else row).strip())
        return said


def load(path: str) -> Asker:
    saved = torch.load(path, map_location=lm.DEVICE)
    language = lm.Language(saved["rank"], saved["blind"])
    for p, w in zip(language.learned, saved["low_rank"]):
        p.data.copy_(w)
    head = lm.Head().to(lm.DEVICE)
    head.load_state_dict(saved["head"])
    return Asker(language, head)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--check", type=int, default=0, help="measure on this many held-out questions")
    ap.add_argument("questions", nargs="*")
    args = ap.parse_args()
    asker = load(args.weights)
    for text, answer in zip(args.questions, asker.ask([t + "\nAnswer:" for t in args.questions])):
        print(f"{text}  ->  {answer}")
    if args.check:
        for name, held in (("trained phrasings", False), ("held-out phrasings", True)):
            q = lm.questions(args.check, np.random.default_rng(31_337 + held), held, wide=True)
            want = [("yes" if a else "no") if op >= 5 else str(a) for a, op in zip(q["answer"].tolist(), q["op"].tolist())]
            said = asker.ask(q["text"])
            print(f"{name}: {np.mean([s == w for s, w in zip(said, want)]):.4f} of {args.check:,} said exactly right")
