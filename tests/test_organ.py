"""The organ is the machine's arithmetic: exact on whole numbers, continuous between them."""
import random

import numpy as np

from fiw import asm, gen, organ
from fiw.ref import Machine

ORGAN = organ.compile_organ()
EDGES = [0, 1, 2, 255, 256, 0x7FFF, 0x8000, 0x8001, 0xFFFE, 0xFFFF]


def results(x, n):
    feed = np.concatenate([organ.bundle(x), organ.bundle(n)], axis=-1)
    return organ.apply(ORGAN, feed)


def test_exact_on_whole_numbers():
    rng = np.random.default_rng(1)
    x = np.concatenate([rng.integers(0, 65536, 200_000), np.repeat(EDGES, len(EDGES))])
    n = np.concatenate([rng.integers(0, 65536, 200_000), np.tile(EDGES, len(EDGES))])
    n[:5000] = x[:5000]                                         # some equal pairs
    got = results(x, n)
    for k, op in enumerate(organ.OPS):
        want = organ.truth(op, x, n)
        assert (got[:, k] == want).all(), (op, int((got[:, k] != want).sum()))
    print(f"organ: {len(x):,} pairs, {len(organ.OPS)} operations, all exact; "
          f"{ORGAN['units']} gated units in {len(ORGAN['layers'])} layers")


def test_it_is_the_reference_machine():
    """The organ against fiw/ref.py itself, one instruction at a time."""
    code = {"add": asm.OP_ADD, "and": asm.OP_AND, "or": asm.OP_OR, "xor": asm.OP_XOR, "mul": asm.OP_MUL,
            "eq": asm.OP_EQ, "lt": asm.OP_LT, "ult": asm.OP_ULT}
    rng = random.Random(2)
    for k, op in enumerate(organ.OPS):
        ins = asm.alu(asm.IN_T, code[op], asm.OUT_T, d=-1)      # IN is T, N is under it
        for _ in range(40):
            n, x = gen._value(rng), gen._value(rng)
            m = Machine([i for v in (n, x) for i in asm.push(v)] + [ins])
            while not m.halted:
                m.step()
            assert int(results(np.array([x]), np.array([n]))[0, k]) == m.state().ds[-1], (op, n, x)


def test_continuous_between_whole_numbers():
    """Numbers a little off whole give results a little off: a tenth the nudge, a tenth the change."""
    rng = np.random.default_rng(3)
    x, n = rng.integers(100, 200, 2000), rng.integers(100, 200, 2000)       # far from any wrap
    feed = np.concatenate([organ.bundle(x), organ.bundle(n)], axis=-1)
    nudge = rng.normal(0, 1.0, feed.shape)
    exact = organ.apply(ORGAN, feed)
    moved = [np.abs(organ.apply(ORGAN, feed + size * nudge) - exact) for size in (1e-6, 1e-7)]
    for k, op in enumerate(organ.OPS):
        if op in ("add", "and", "or", "xor", "mul"):
            assert moved[0][:, k].max() < 1.0, (op, moved[0][:, k].max())
            ratio = moved[0][:, k].sum() / moved[1][:, k].sum()
            assert 9.0 < ratio < 11.0, (op, ratio)
