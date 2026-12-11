"""The compiled weights, run as an ordinary transformer, against the traces."""
import random

import numpy as np

from fiw import asm, build, check, gen, spec
from fiw.ref import Machine, Stopped

MODEL = None


def model():
    global MODEL
    MODEL = MODEL or build.compile_model()
    return MODEL


def short_programs(n, seed):
    rng = random.Random(seed)
    scope = gen.in_scope_alu()
    out = []
    while len(out) < n:
        ins = rng.choice(scope)
        image, steps, _ = gen.alu_case(ins, rng, small=True)
        m = Machine(image, gen.KEYS)
        try:
            for _ in range(steps):
                m.step()
        except Stopped:
            continue
        out.append(m.tokens)
    return out


def test_dense_matches_trace():
    w, config = model()
    compared = 0
    lowest = 1.0
    for tokens in short_programs(20, 5):
        logits, peak = build.forward(w, config, tokens)
        first = check.boot_length(tokens) - 1
        pred = logits[first:-1].argmax(axis=1)
        want = np.array(tokens[first + 1:])
        assert (pred == want).all(), [(int(p), spec.token_name(int(a)), spec.token_name(int(b)))
                                      for p, (a, b) in enumerate(zip(pred, want)) if a != b][:5]
        compared += len(want)
        lowest = min(lowest, peak)
    print(f"dense transformer: positions compared {compared}; lowest peak attention weight {lowest!r}")
    assert compared > 500
    assert lowest > 1 - 1e-9          # every head, at every position, looks at exactly one place


def test_parameters_reported():
    w, config = model()
    assert config["n_layers"] > 0 and config["nonzero_params"] > 0
