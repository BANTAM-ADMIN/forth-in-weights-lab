"""Two operations asked in English: the questions, the loss over routes, the float32 chain."""
import numpy as np
import torch

from fiw import lm, lm2, organ

LM = lm.Language(blind=True, slots=lm2.SLOTS)


def test_questions_are_right_on_every_set_of_numbers():
    for kw in ({}, {"held_pairs": True}, {"held_frame": True}):
        q = lm2.questions(1500, np.random.default_rng(1), **kw)
        rows = np.arange(1500)[:, None]
        a, b, c = (q["nums"][rows, :, q[k][:, None]][:, 0] for k in ("a", "b", "c"))       # (n, sets)
        for i in range(1500):
            o1, o2 = organ.OPS[q["op1"][i]], organ.OPS[q["op2"][i]]
            u = organ.truth(o1, *((b[i], a[i]) if q["a_is_n"][i] else (a[i], b[i])))
            want = organ.truth(o2, *((c[i], u) if q["result_is_n"][i] else (u, c[i])))
            assert (q["answer"][i] == want).all(), q["text"][i]
            assert ((q["op1"][i], q["op2"][i]) in lm2.HELD_PAIRS) == bool(kw.get("held_pairs"))
        for k in (5, 6, 7) if not kw.get("held_pairs") else ():
            assert 0.2 < (q["answer"][q["op2"] == k] != 0).mean() < 0.8, k
    assert (LM.read(q["text"])["value"].cpu().numpy() == q["nums"][:, 0]).all()             # the text shows the first set


def test_the_spelled_out_route_has_no_loss_and_gives_every_answer_in_float32():
    q = lm2.questions(300, np.random.default_rng(2), held_frame=True)
    head = lm2.Head2().to(lm.DEVICE)
    route = lm2.spelled_out(q)
    big = lambda idx, n: 50.0 * torch.nn.functional.one_hot(torch.as_tensor(idx), n).float().to(lm.DEVICE)
    force = lambda r: (lambda batch: (torch.stack([big(r[:, 0], lm2.SLOTS), big(r[:, 1], lm2.SLOTS)], 1),
                                      torch.stack([big(r[:, 3], lm2.SLOTS + 1), big(r[:, 4], lm2.SLOTS + 1)], 1), big(r[:, 2], 8), big(r[:, 5], 8)))
    batch = lm2.with_numbers(LM.read(q["text"]), q)
    head.choices = force(route)
    assert float(head.loss(batch)) < 1e-6
    for g in range(q["nums"].shape[1]):
        got, took = head.answer({**batch, "value": batch["nums"][:, g]})
        assert (got.cpu().numpy() == q["answer"][:, g]).all() and (took.cpu().numpy() == route).all()
    wrong = route.copy()
    wrong[:, 2] = (wrong[:, 2] + 1) % 8
    head.choices = force(wrong)
    assert float(head.loss(batch)) > 5.0
