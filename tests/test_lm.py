"""The organ beside a real language model: the questions, the number reader, the float32 chain."""
import numpy as np
import torch

from fiw import lm, organ

LM = lm.Language()


def test_questions_are_right_and_cover_both_sets_of_phrasings():
    for held, wide in ((False, False), (True, False), (False, True)):
        q = lm.questions(4000, np.random.default_rng(1), held, wide)
        for k, op in enumerate(organ.OPS):
            rows = q["op"] == k
            assert rows.sum() > 300
            n, x = q["nums"][rows, q["n_slot"][rows]], q["nums"][rows, q["in_slot"][rows]]
            assert (q["answer"][rows] == organ.truth(op, x, n)).all(), op
        for k in (5, 6, 7):                                     # yes/no answers go both ways
            assert 0.25 < (q["answer"][q["op"] == k] != 0).mean() < 0.75, k
    a, b = set(lm.questions(9000, np.random.default_rng(2), False, wide=True)["text"]), set(lm.questions(3000, np.random.default_rng(2), True)["text"])
    strip = lambda t: "".join(c for c in t if not c.isdigit())
    assert not {strip(t) for t in a} & {strip(t) for t in b}    # no held-out wording was trained on


def test_the_reader_gets_every_number_from_the_tokens():
    q = lm.questions(3000, np.random.default_rng(3), False)
    got = LM.read(q["text"])
    assert (got["value"].cpu().numpy() == q["nums"]).all()
    assert (got["used"].cpu().numpy() == q["used"]).all()
    assert got["e"].dtype == (torch.float16 if lm.DEVICE.type == "cuda" else torch.float32)


def test_the_spelled_out_route_is_exact_in_float32_beside_a_float16_model():
    q = lm.questions(6000, np.random.default_rng(4), True)
    head = lm.Head().to(lm.DEVICE)
    assert head.organ.read.dtype == torch.float32 and head.adapter.read.dtype == torch.float32
    big = lambda idx, n: 50.0 * torch.nn.functional.one_hot(torch.as_tensor(idx), n).float().to(lm.DEVICE)
    head.choices = lambda batch: (torch.stack([big(q["in_slot"], lm.SLOTS), big(q["n_slot"], lm.SLOTS)], 1), big(q["op"], 8))
    batch = LM.read(q["text"])
    got, route = head.answer(batch)
    assert (got.cpu().numpy() == q["answer"]).all()
    batch["answer"] = torch.as_tensor(q["answer"]).to(lm.DEVICE)
    assert float(head.loss(batch)) < 1e-6


def test_low_rank_layers_start_as_no_change_and_then_learn():
    tuned = lm.Language(rank=4)
    q = lm.questions(64, np.random.default_rng(5), False, wide=True)
    with torch.no_grad():
        plain, first = LM.features(q["text"])["e"].float(), tuned.features(q["text"])["e"].float()
    assert torch.nn.functional.cosine_similarity(plain, first, dim=-1).min() > 0.99       # float16 against bfloat16
    assert (tuned.features(q["text"])["value"].cpu().numpy() == q["nums"]).all()
    head = lm.Head().to(lm.DEVICE)
    loss = head.loss({**tuned.features(q["text"]), "answer": torch.as_tensor(q["answer"]).to(lm.DEVICE)})
    loss.backward()
    assert len(tuned.learned) == 2 * 2 * 28 and all(p.grad is not None for p in tuned.learned)
    assert sum(float(p.grad.abs().sum()) for p in tuned.learned) > 0


def test_blind_the_model_sees_no_digits_but_the_numbers_are_still_read():
    blind = lm.Language(blind=True)
    a, b = (lm.questions(500, np.random.default_rng(6), False, wide=True) for _ in range(2))
    b = dict(b, text=[__import__("re").sub(r"\d+", lambda m: str((int(m.group()) * 7 + 3) % 65536), t) for t in a["text"]])
    fa, fb = blind.read(a["text"]), blind.read(b["text"])
    assert (fa["value"].cpu().numpy() == a["nums"]).all() and (fa["used"].cpu().numpy() == a["used"]).all()
    assert (fa["value"] != fb["value"]).any()
    assert torch.equal(fa["e"], fb["e"]) and torch.equal(fa["keys"], fb["keys"])    # same wording, other numbers: same states
    assert not torch.equal(fa["keys"][:, 0], fa["keys"][:, 1])


def test_blind_reading_runs_each_wording_once_and_gives_the_same_states():
    blind = lm.Language(blind=True)
    q = lm.questions(400, np.random.default_rng(7), False, wide=True)
    fast = blind.read(q["text"])
    slow = [blind.features(q["text"][lo:lo + 50]) for lo in range(0, 400, 50)]
    for k in ("e", "keys"):
        a, b = fast[k].float(), torch.cat([p[k] for p in slow]).float()
        assert torch.nn.functional.cosine_similarity(a.flatten(1), b.flatten(1), dim=-1).min() > 0.999, k
    assert (fast["value"].cpu().numpy() == q["nums"]).all() and (fast["used"].cpu().numpy() == q["used"]).all()
