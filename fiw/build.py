"""Compile the circuit into transformer weights, and run them.

    python -m fiw.build --out out/model
"""
import argparse
from pathlib import Path

import numpy as np
from chipformer.compile import compile_graph

from fiw import circuit, spec


def compile_model():
    """(weights, config) of the transformer that is the hexaforth-16 circuit."""
    return compile_graph(circuit.build(), vocab_size=spec.VOCAB_SIZE)


def forward(w: dict[str, np.ndarray], config: dict, tokens: list[int]) -> tuple[np.ndarray, float]:
    """A plain decoder-only forward pass over the whole sequence, in fp64.

    The same computation as the vendored dense.forward, which it is kept
    beside; this one also returns the smallest of every head's largest
    attention weight, so that "attention is exactly one-hot" can be checked.
    """
    n = len(tokens)
    t = np.arange(n, dtype=np.float64)
    r = w["embed.token"][np.asarray(tokens)] + np.stack([t, t * t], 1) @ w["embed.pos_poly"].T
    peak = 1.0
    causal = np.triu_indices(n, 1)
    for layer, lay in enumerate(config["layers"]):
        attn = np.zeros_like(r)
        for h in range(lay["heads"]):
            p = f"layers.{layer}.attn.{h}"
            scores = (r @ w[f"{p}.wq"].T) @ (r @ w[f"{p}.wk"].T).T
            scores[causal] = -np.inf
            scores -= scores.max(axis=1, keepdims=True)
            prob = np.exp(config["beta"] * scores)
            prob /= prob.sum(axis=1, keepdims=True)
            peak = min(peak, float(prob.max(axis=1).min()))
            attn += (prob @ (r @ w[f"{p}.wv"].T)) @ w[f"{p}.wo"].T
        r = r + attn
        p = f"layers.{layer}.ffn"
        r = r + (np.maximum(r @ w[f"{p}.w_gate"].T, 0.0) * (r @ w[f"{p}.w_up"].T)) @ w[f"{p}.w_down"].T
    return r @ w["unembed"].T, peak


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the hexaforth-16 transformer weights")
    ap.add_argument("--out", type=Path, default=None, help="write the weights here as .npz")
    args = ap.parse_args()
    w, config = compile_model()
    heads = sum(lay["heads"] for lay in config["layers"])
    units = sum(lay["ffn_units"] for lay in config["layers"])
    print(f"layers {config['n_layers']}, width {config['d_model']}, heads {heads}, "
          f"feed-forward units {units}, vocabulary {config['vocab_size']}")
    print(f"parameters {config['params']:,} ({config['nonzero_params']:,} nonzero)")
    core = sum(int(np.count_nonzero(a)) for name, a in w.items()
               if not name.startswith(("embed.token", "unembed")))
    print(f"nonzero outside the token embedding and unembedding: {core:,}")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.out / "model.npz", **w)
        print(f"written to {args.out / 'model.npz'}")


if __name__ == "__main__":
    main()
