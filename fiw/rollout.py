"""The transformer's weights, run free: each token it writes is the next it reads.

    python -m fiw.rollout kernel/sessions/sq.txt

This is the compiled weights and nothing else: token and position embedding,
softmax attention, the gated feed-forward layers, the unembedding, in fp64,
exactly as fiw.build.forward does it.  The one difference is bookkeeping:
that pass works out every position at once and so holds a table of every
position against every other, which a kernel session is far too long for.
Here each position is worked out once, when it is reached, and the key and
value each head made for it are kept (what a "KV cache" is).  The numbers
are the same.

Nearly every weight is zero (1.26 million of 131 million are not), so each
matrix is applied through its columns that have anything in them.  A product
with a column of zeros is zero; leaving it out changes no number.

The boot record is given.  From there the model is on its own: the token
with the largest logit is appended and fed back, until it writes HALT.  The
reference model's trace is used only to see whether it wrote the same.
"""
import sys
import time

import numpy as np

from fiw import build, check, kernel, spec


class Cols:
    """A weight matrix, applied to a vector through its columns that are not all zero."""

    def __init__(self, m: np.ndarray):
        self.cols = np.flatnonzero(np.any(m != 0, axis=0))
        self.m = np.ascontiguousarray(m[:, self.cols])
        self.rows = m.shape[0]

    def __matmul__(self, x: np.ndarray) -> np.ndarray:
        return self.m @ x[self.cols]


class Rollout:
    def __init__(self, w: dict[str, np.ndarray], config: dict, capacity: int, dtype=np.float64):
        self.dtype = dtype
        self.beta = dtype(config["beta"])
        self.embed, self.pos, self.unembed = w["embed.token"], w["embed.pos_poly"], Cols(w["unembed"])
        self.layers = []
        for layer, lay in enumerate(config["layers"]):
            heads = []
            for h in range(lay["heads"]):
                p = f"layers.{layer}.attn.{h}"
                wq, wk, wv, wo = (Cols(w[f"{p}.{x}"]) for x in ("wq", "wk", "wv", "wo"))
                heads.append((wq, wk, wv, wo, np.zeros((capacity, wk.rows), dtype), np.zeros((capacity, wv.rows), dtype)))
            p = f"layers.{layer}.ffn"
            self.layers.append((heads, Cols(w[f"{p}.w_gate"]), Cols(w[f"{p}.w_up"]), Cols(w[f"{p}.w_down"])))
        self.t = 0
        self.peak = 1.0                 # the smallest of every head's largest attention weight

    def feed(self, token: int) -> np.ndarray:
        """Take one more token; the residual stream at its position after the last layer."""
        t = self.t
        r = self.embed[token] + self.pos @ np.array([float(t), float(t) * t], dtype=self.dtype)
        for heads, gate, up, down in self.layers:
            attn = np.zeros_like(r)
            for wq, wk, wv, wo, keys, values in heads:
                keys[t] = wk @ r
                values[t] = wv @ r
                scores = keys[:t + 1] @ (wq @ r)
                prob = np.exp(self.beta * (scores - scores.max()))
                prob /= prob.sum()
                self.peak = min(self.peak, float(np.nan_to_num(prob.max())))
                attn += wo @ (prob @ values[:t + 1])
            r = r + attn
            r = r + down @ (np.maximum(gate @ r, 0.0) * (up @ r))
        self.t += 1
        return r

    def choose(self, r: np.ndarray) -> int:
        return int(np.argmax(self.unembed @ r))


def free_run(w, config, tokens: list[int], progress: int = 0, dtype=np.float64) -> dict:
    """Give the boot record of `tokens`, let the weights write the rest, and compare."""
    boot = check.boot_length(tokens)
    model = Rollout(w, config, len(tokens) + 8, dtype)
    start = time.time()
    r = None
    for tok in tokens[:boot]:
        r = model.feed(tok)
    written = []
    while len(written) < len(tokens) - boot + 4:
        assert r is not None
        tok = model.choose(r)
        written.append(tok)
        if tok in (spec.HALT, spec.FAULT):
            break
        r = model.feed(tok)
        if progress and len(written) % progress == 0:
            print(f"  {len(written):,} tokens written, {time.time() - start:.0f} s", flush=True)
    want = tokens[boot:]
    same = sum(1 for a, b in zip(written, want) if a == b)
    first = next((i for i, (a, b) in enumerate(zip(written, want)) if a != b), None)
    return {"given": boot, "written": len(written), "wanted": len(want), "same": same,
            "identical": written == want, "first_difference": first, "peak": model.peak,
            "seconds": round(time.time() - start, 1), "last": spec.token_name(written[-1])}


def session(keys: bytes, progress: int = 0) -> list[dict]:
    """Free-run every trace of a kernel session on the weights."""
    w, config = build.compile_model()
    traces, _ = kernel.run(keys)
    out = []
    for m in traces:
        r = free_run(w, config, m.tokens, progress)
        r["instructions"] = len(m.records) - (1 if m.halted else 0)
        out.append(r)
    return out


if __name__ == "__main__":
    for i, r in enumerate(session(open(sys.argv[1], "rb").read(), progress=10_000)):
        print(f"trace {i}: {r}")
