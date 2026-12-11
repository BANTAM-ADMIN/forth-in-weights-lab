"""The model using a computed result: the questions, the write into the middle of the model, the loss."""
import numpy as np
import torch

from fiw import lm, use

SPEAKER = use.Speaker(rank=4).to(lm.DEVICE)


def test_what_should_be_said():
    assert use.said(42352, "digits", 0) == " 42352" and use.said(0, "digits", 0) == " 0"
    assert use.said(7, "parity", 0) == " odd" and use.said(42352, "parity", 0) == " even"
    assert use.said(0, "count", 0) == " 1" and use.said(999, "count", 0) == " 3" and use.said(65535, "count", 0) == " 5"
    assert use.said(42352, "last", 0) == " 2"
    assert use.said(1000, "size", 1000) == " no" and use.said(1001, "size", 1000) == " yes"
    q = use.questions(2000, np.random.default_rng(1))
    assert (q["op"] < 5).all() and len(set(q["task"])) == len(use.TASKS)
    got = SPEAKER.language.tokens(q["text"][:200])[1].cpu().numpy()[:, :lm.SLOTS]
    assert (got == q["nums"][:200]).all()                       # the added sentence brings no numbers of its own


def test_the_write_reaches_the_output_and_nothing_else_does():
    q = use.questions(32, np.random.default_rng(2))
    value = torch.as_tensor(q["answer"]).float().to(lm.DEVICE)
    torch.nn.init.normal_(SPEAKER.write.weight, std=0.5)
    with torch.no_grad():
        t, *_ = SPEAKER.language.tokens(q["text"])
        where = t["attention_mask"].sum(1) - 1
        a = SPEAKER.run(t["input_ids"], t["attention_mask"], where, SPEAKER.vector(value)).float()
        b = SPEAKER.run(t["input_ids"], t["attention_mask"], where, SPEAKER.vector(value.flip(0))).float()
        none = SPEAKER.run(t["input_ids"], t["attention_mask"], where, None).float()
        zero = SPEAKER.run(t["input_ids"], t["attention_mask"], where, torch.zeros(32, 1024, device=lm.DEVICE)).float()
    rows = torch.arange(32, device=lm.DEVICE)
    assert torch.equal(none, zero)
    assert (a[rows, where] - b[rows, where]).abs().max() > 1e-2          # another value, another state at the end
    assert torch.equal(a[:, 0], none[:, 0])                              # earlier positions cannot see it


def test_the_loss_teaches_the_write_and_the_layers():
    q = use.questions(16, np.random.default_rng(3))
    value = torch.as_tensor(q["answer"]).float().to(lm.DEVICE)
    loss = SPEAKER.loss(q["text"], value, [use.said(a, use.TASKS[t][1], th) for a, t, th in zip(q["answer"], q["task"], q["threshold"])])
    assert 0.5 < float(loss) < 30
    loss.backward()
    assert float(SPEAKER.write.weight.grad.abs().sum()) > 0
    assert all(p.grad is not None for p in SPEAKER.language.learned)
    said = SPEAKER.say(q["text"], value)
    assert len(said) == 16 and all(isinstance(s, str) for s in said)
