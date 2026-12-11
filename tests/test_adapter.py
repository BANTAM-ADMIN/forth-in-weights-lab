"""The adapter turns an organ result back into an operand: value in, value and 16 bits out."""
import numpy as np

from fiw import organ

ORGAN = organ.compile_organ()
ADAPTER = organ.compile_adapter()
EDGES = [0, 1, 2, 15, 16, 255, 256, 4095, 4096, 0x7FFF, 0x8000, 0x8001, 0xFFFE, 0xFFFF]


def test_every_value():
    v = np.arange(1 << 16)
    got = organ.apply(ADAPTER, v[:, None].astype(np.float64))
    assert (got == organ.bundle(v)).all(), int((got != organ.bundle(v)).any(axis=1).sum())
    print(f"adapter: all 65,536 values exact; {ADAPTER['units']} gated units in {len(ADAPTER['layers'])} layers")


def chain(first, second, a, b, c, u_is_n):
    """(a first b) second c if u_is_n, else a second (b first c): organ, adapter, organ."""
    x, n = (b, a) if u_is_n else (c, b)
    u = organ.apply(ORGAN, np.concatenate([organ.bundle(x), organ.bundle(n)], -1))[:, organ.OPS.index(first)]
    ub = organ.apply(ADAPTER, u[:, None])                       # the organ's own output, not rounded
    feed = [organ.bundle(c), ub] if u_is_n else [ub, organ.bundle(a)]
    return organ.apply(ORGAN, np.concatenate(feed, -1))[:, organ.OPS.index(second)]


def test_two_operations_in_a_row():
    rng = np.random.default_rng(5)
    e = np.array(EDGES)
    grid = np.stack(np.meshgrid(e, e, e), -1).reshape(-1, 3)
    abc = np.concatenate([rng.integers(0, 1 << 16, (20_000, 3)), grid])
    a, b, c = abc.T
    for first in organ.OPS:
        for second in organ.OPS:
            left = organ.truth(second, c, organ.truth(first, b, a))
            assert (chain(first, second, a, b, c, True) == left).all(), (first, second, "left")
            right = organ.truth(second, organ.truth(first, c, b), a)
            assert (chain(first, second, a, b, c, False) == right).all(), (first, second, "right")
    print(f"chains: {len(abc):,} triples, 64 pairs of operations, both shapes, all exact")
