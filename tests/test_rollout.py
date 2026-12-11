"""The weights themselves, free-running: what they write is what the machine did."""
from fiw import build, rollout
from fiw.programs import PROGRAMS
from fiw.ref import Machine

MODEL = build.compile_model()


def test_free_running_programs():
    for name in ("count_up", "recursive", "hello"):
        m = Machine(PROGRAMS[name])
        while not m.halted:
            m.step()
        r = rollout.free_run(*MODEL, m.tokens)
        print(f"{name}: {r}")
        assert r["identical"] and r["last"] == "HALT" and r["peak"] > 1 - 1e-9


def test_columns_are_the_same_numbers():
    """Applying a matrix through its nonzero columns gives exactly what the whole matrix gives."""
    import numpy as np
    w, _ = MODEL
    rng = np.random.default_rng(1)
    for name in ("unembed", "layers.3.ffn.w_gate", "layers.0.attn.0.wk"):
        x = rng.integers(-1000, 1000, w[name].shape[1]).astype(float)
        assert (rollout.Cols(w[name]) @ x == w[name] @ x).all(), name


def test_a_wrong_weight_is_noticed():
    """One weight changed: the free run must stop agreeing."""
    import numpy as np
    w, config = MODEL
    m = Machine(PROGRAMS["count_up"])
    while not m.halted:
        m.step()
    bad = dict(w)
    name = "layers.0.attn.0.wv"
    bad[name] = w[name].copy()
    r0, c0 = np.argwhere(bad[name] != 0)[0]
    bad[name][r0, c0] += 1.0
    assert not rollout.free_run(bad, config, m.tokens)["identical"]
