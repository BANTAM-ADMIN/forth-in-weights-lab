"""The answer said as tokens: value to decimal digits by a fixed circuit, then out through the model's own output layer."""
import numpy as np
import torch

from fiw import lm, organ, say
from fiw.compose import Frozen

LM = lm.Language(blind=True)


def test_decimal_digits_of_every_value_in_float32():
    circuit = Frozen(organ.compile_decimal()).float().to(lm.DEVICE)
    v = torch.arange(1 << 16, device=lm.DEVICE)
    got = circuit(v.float().unsqueeze(-1)).round().long()
    want = torch.stack([(v // 10 ** k) % 10 for k in (4, 3, 2, 1, 0)], 1)
    assert got.dtype == torch.int64 and (got == want).all(), int((got != want).any(1).sum())


def test_every_token_it_writes_comes_back_out_of_the_output_layer():
    asker = say.Asker(LM, lm.Head().to(lm.DEVICE))
    tokens = torch.tensor(sorted(set(range(lm.DIGIT0, lm.DIGIT0 + 10)) | {asker.space, asker.stop, *asker.words.values()}), device=lm.DEVICE)
    state = torch.randn(len(tokens), 1024, device=lm.DEVICE) * 3
    assert (asker.through_output_layer(state, tokens) == tokens).all()


def test_it_says_the_answer():
    q = lm.questions(200, np.random.default_rng(8), True)
    head = lm.Head().to(lm.DEVICE)
    big = lambda idx, n: 50.0 * torch.nn.functional.one_hot(torch.as_tensor(idx), n).float().to(lm.DEVICE)
    head.choices = lambda batch: (torch.stack([big(q["in_slot"], lm.SLOTS), big(q["n_slot"], lm.SLOTS)], 1), big(q["op"], 8))
    said = say.Asker(LM, head).ask(q["text"], batch=200)
    want = [("yes" if a else "no") if op >= 5 else str(a) for a, op in zip(q["answer"].tolist(), q["op"].tolist())]
    assert said == want, [(s, w) for s, w in zip(said, want) if s != w][:5]
