"""The composition task and the chain, before any training."""
import numpy as np
import torch

from fiw import compose, organ
from fiw.reflex import to_torch


def test_questions_are_what_they_say():
    q = compose.questions(5000, np.random.default_rng(1), list(range(128)))
    rows = np.arange(5000)
    a, b, c = (q["value"][rows, q["numpos"][:, s]] for s in (compose.A, compose.B, compose.C))
    for i in range(5000):
        f, g = organ.OPS[q["op1"][i]], organ.OPS[q["op2"][i]]
        if q["right_shape"][i]:
            want = organ.truth(f, organ.truth(g, c[i], b[i]), a[i])
        else:
            want = organ.truth(g, c[i], organ.truth(f, b[i], a[i]))
        assert q["answer"][i] == want
    assert (q["kind"][rows[:, None], q["numpos"]] == compose.NUM)[q["used"]].all()
    assert (q["kind"] == compose.NUM).sum() == q["used"].sum()
    assert len(compose.HELD) == 16 and not set(compose.SEEN) & compose.HELD


def test_the_spelled_out_route_is_right_and_scored_right():
    """Force the route each question spells out: the chain must give the answer, and the loss must be near zero."""
    torch.manual_seed(0)
    model = compose.Chain().to(compose.DEVICE)
    q = compose.questions(300, np.random.default_rng(2), list(range(128)))
    batch = to_torch(q)
    r = q["right_shape"]
    route = np.stack([np.where(r, compose.C, compose.B), np.where(r, compose.B, compose.A), np.where(r, q["op2"], q["op1"]),
                      np.where(r, compose.U, compose.C), np.where(r, compose.A, compose.U), np.where(r, q["op1"], q["op2"])], 1)
    assert compose.meant(q, route).all()
    big = lambda idx, n: 50.0 * torch.nn.functional.one_hot(torch.as_tensor(idx), n).float().to(compose.DEVICE)
    forced = (torch.stack([big(route[:, 0], 6), big(route[:, 1], 6)], 1),
              torch.stack([big(route[:, 3], 7), big(route[:, 4], 7)], 1), big(route[:, 2], 8), big(route[:, 5], 8))
    model.choices = lambda batch: forced
    got, took = model.answer(batch)
    assert (took.cpu().numpy() == route).all()
    assert (got.cpu().numpy() == q["answer"]).all()
    assert float(model.loss(batch)) < 1e-6
    wrong = (forced[0], forced[1], forced[2].roll(1, 1), forced[3])         # a different first result
    model.choices = lambda batch: wrong
    assert float(model.loss(batch)) > 5.0


def test_grouped_questions_share_everything_but_the_numbers():
    q = compose.questions(400, np.random.default_rng(3), compose.SEEN, group=4)
    for name in ("kind", "numpos", "used", "combo"):
        assert (q[name].reshape(100, 4, -1) == q[name].reshape(100, 4, -1)[:, :1]).all(), name
    assert (q["value"].reshape(100, 4, -1) != q["value"].reshape(100, 4, -1)[:, :1]).any()


def test_a_route_right_for_only_some_of_a_group_does_not_count():
    torch.manual_seed(0)
    model = compose.Chain(group=4).to(compose.DEVICE)
    eq = organ.OPS.index("eq")
    kind = 0 * 64 + organ.OPS.index("add") * 8 + eq                         # (a add b) eq c: sometimes yes
    q = compose.questions(400, np.random.default_rng(4), [kind], group=4)
    yes = (q["answer"] == 65535).reshape(100, 4)
    assert (yes.any(1) & ~yes.all(1)).sum() > 50
    big = lambda idx, n: 50.0 * torch.nn.functional.one_hot(torch.full((400,), idx), n).float().to(compose.DEVICE)
    always_yes = (torch.stack([big(compose.A, 6), big(compose.A, 6)], 1),   # a eq a, then U eq U
                  torch.stack([big(compose.U, 7), big(compose.U, 7)], 1), big(eq, 8), big(eq, 8))
    model.choices = lambda batch: always_yes
    assert float(model.loss(to_torch(q))) > 5.0
    model.group = 1                                                         # one at a time, it is right when the answer is yes
    assert float(model.loss(to_torch(q))) < 0.75 * 50.0
