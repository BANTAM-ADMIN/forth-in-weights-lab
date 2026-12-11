"""The join's fixed code (fiw/join.py): what is asked, what is written, how the untouched model is graded."""
from types import SimpleNamespace

import numpy as np
import torch

from fiw import join, organ


def test_arithmetic_is_the_organs():
    rng = np.random.default_rng(0)
    n, x = rng.integers(0, 1 << 16, (2, 500))
    got = join.alu(torch.as_tensor(n), torch.as_tensor(x))
    for k, op in enumerate(join.OPS):
        assert (got[k].numpy() == organ.truth(op, x, n)).all(), op


def test_what_is_written_is_the_digits_and_the_bits():
    v = torch.tensor([0, 7, 40961, 65535])
    f = join.Joined.vector(SimpleNamespace(write=lambda t: t), v)
    assert f.shape == (4, 66)
    for row, value in zip(f, v.tolist()):
        digits = row[:50].view(5, 10).argmax(1).tolist()
        assert int("".join(map(str, digits))) == value and row[:50].sum() == 5
        assert sum(int(b) << i for i, b in enumerate(row[50:].tolist())) == value


def test_questions_and_answers():
    q = join.questions(400, np.random.default_rng(1))
    want = join.expected(q)
    for i in range(400):
        if q["op"][i] >= join.FLAGS:
            assert q["task"][i] == 0 and want[i] in (" yes", " no") and (want[i] == " yes") == bool(q["answer"][i])
        assert q["text"][i].endswith("\nAnswer:")
    assert {t for t in q["task"]} == set(range(5))


def test_lenient_grading():
    q = {"op": np.array([4, 4, 5, 0]), "task": np.array([0, 0, 0, 1]), "threshold": np.array([100] * 4),
         "nums": np.array([[300, 400, 0, 0]] * 4), "n_slot": np.array([0] * 4), "in_slot": np.array([1] * 4),
         "answer": np.array([(300 * 400) & 65535, (300 * 400) & 65535, 0, 700])}
    assert join.lenient(" 120,000", q, 0) and join.lenient(" 54464", q, 1) and not join.lenient(" 12", q, 0)
    assert join.lenient(" No, they differ.", q, 2) and not join.lenient(" Yes", q, 2)
    assert join.lenient(" The result is even", q, 3) and not join.lenient(" odd", q, 3)
