"""What the machine asks of the arithmetic it runs on.

    python -m fiw.audit

Two measurements, for deciding whether its weights could sit in an ordinary
language model, whose numbers are 32, 16 or fewer bits and not 64:

1. For every attention head, the largest score it has to hold exactly while
   running a real kernel session.  A float holds whole numbers exactly up to
   2^53 (64-bit), 2^24 (32-bit), 2^11 (16-bit) or 2^8 (bfloat16).
2. The weights run free at each precision on a short program, to see whether
   they still write the right tokens, and where they first go wrong.
"""
import math

import numpy as np
from chipformer.dsl.batch import ev_batch
from chipformer.dsl.evaluate import LiChao
from chipformer.dsl.graph import FFN, ONE

from fiw import build, circuit, kernel, rollout, spec
from fiw.programs import PROGRAMS
from fiw.ref import Machine

EXACT_BITS = {"float64": 53, "float32": 24, "float16": 11, "bfloat16": 8}


def magnitudes(tokens: list[int]) -> tuple[list[tuple[str, float, float]], float]:
    """(per head: name, largest |score|, largest |value carried|), and the largest number in the stream."""
    g = circuit.build()
    n = len(tokens)
    m = np.zeros((n, len(g.dims)))
    m[:, ONE] = 1.0
    toks = np.asarray(tokens, dtype=np.int64)
    uniq, inv = np.unique(toks, return_inverse=True)
    for d, fn in g.token_fns.items():
        m[:, d] = np.array([float(fn(int(u))) for u in uniq])[inv]
    for d, fn in g.pos_fns.items():
        m[:, d] = [float(fn(t)) for t in range(n)]
    heads = []
    for node in g.nodes:
        if isinstance(node, FFN):
            acc = np.zeros(n)
            for c, a, b in node.terms:
                acc += float(c) * ev_batch(a, m) * np.maximum(ev_batch(b, m), 0.0)
            m[:, node.out] = acc
            continue
        kx, ky, q = ev_batch(node.kx, m), ev_batch(node.ky, m), ev_batch(node.q, m)
        lo, hi = node.q_range
        worst = np.abs(kx).max() * max(abs(lo), abs(hi)) + np.abs(ky).max()
        if lo == hi:
            score = kx * lo + ky
            run = np.maximum.accumulate(score)
            src = np.maximum.accumulate(np.where(score > np.concatenate([[-np.inf], run[:-1]]), np.arange(n), 0))
        else:
            src = np.empty(n, dtype=np.int64)
            tree = LiChao(lo, hi)
            for t, (a, b, x) in enumerate(zip(kx.astype(np.int64).tolist(), ky.astype(np.int64).tolist(),
                                              q.astype(np.int64).tolist())):
                tree.insert(a, b, t)
                src[t] = tree.query(x)
        carried = 0.0
        for d, v in zip(node.out, node.values):
            col = ev_batch(v, m)[src]
            m[:, d] = col
            carried = max(carried, float(np.abs(col).max()))
        heads.append((node.name, float(worst), carried))
    return heads, float(np.abs(m).max())


def at_precision(dtype) -> dict:
    """The weights, every one stored and every sum done at this precision, free-running on a short program."""
    w, config = build.compile_model()
    w = {k: v.astype(dtype) for k, v in w.items()}
    m = Machine(PROGRAMS["count_up"])
    while not m.halted:
        m.step()
    return rollout.free_run(w, config, m.tokens, dtype=dtype)


if __name__ == "__main__":
    traces, _ = kernel.run(open("/work/kernel/sessions/empty.txt", "rb").read())
    heads, biggest = magnitudes(traces[0].tokens)
    print(f"largest number anywhere in the stream: 2^{math.log2(biggest):.1f}")
    print(f"{'head':14} {'score bits':>10} {'value bits':>10}   fits exactly in")
    for name, worst, carried in heads:
        bits = math.log2(max(worst, 1))
        fits = [k for k, b in EXACT_BITS.items() if bits < b]
        print(f"{name:14} {bits:10.1f} {math.log2(max(carried, 1)):10.1f}   {', '.join(fits) or 'nothing'}")
    for dtype in (np.float64, np.float32, np.float16):
        r = at_precision(dtype)
        print(f"{np.dtype(dtype).name}: wrote {r['same']} of {r['wanted']} tokens right; "
              f"first wrong at {r['first_difference']}; identical: {r['identical']}")
