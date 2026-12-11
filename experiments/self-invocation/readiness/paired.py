"""Train on both edit orders, with exact score constraints on known behavior."""

import json
import sys

import numpy as np
from gguf import GGUFReader

import experiment as e
from panels import HERE, known, matched
from calibrate import CALL, OUT
from data import TRAIN
from experiment_selection import install

DEST = OUT / "paired"
BASE = OUT / "readiness.gguf"
BLIND = {
    "triples": [
        (
            "median3(a, b, c)",
            "return the median of three integers",
            "(a + b + c) / 3",
            "sorted([a, b, c])[1]",
        ),
        (
            "spread3(a, b, c)",
            "return the difference between their largest and smallest values",
            "max(a, b, c)",
            "max(a, b, c) - min(a, b, c)",
        ),
    ],
    "postage": [
        (
            "units(grams)",
            "return the number of 50 gram units needed to cover a positive weight",
            "grams // 50",
            "(grams + 49) // 50",
        ),
        (
            "unused(grams)",
            "return the unused capacity in grams in those units",
            "grams % 50",
            "(-grams) % 50",
        ),
    ],
    "pathparts": [
        (
            "first_part(path)",
            "return the first component of a slash-separated path with no empty components",
            "path[0]",
            "path.split('/')[0]",
        ),
        (
            "last_part(path)",
            "return the last component of the same kind of path",
            "path[-1]",
            "path.split('/')[-1]",
        ),
    ],
    "switches": [
        (
            "all_on(bits)",
            "return whether every switch is on, including True for an empty list",
            "any(bits)",
            "all(bits)",
        ),
        (
            "any_on(bits)",
            "return whether at least one switch is on",
            "all(bits)",
            "any(bits)",
        ),
    ],
}


def main():
    DEST.mkdir(exist_ok=True)
    sha = json.loads((OUT / "audit.json").read_text())["sha256"]
    if sys.argv[1:] == ["--install"]:
        install(
            HERE / "paired.npz", parent=BASE, parent_sha=sha, model=DEST / "paired.gguf"
        )
        return
    if sys.argv[1:]:
        raise ValueError("Expected no arguments or --install")
    protected, training = known(), list(matched(TRAIN))
    rows = protected + training
    features = []
    batch = max(len(r["prefix"]) for r in rows)
    with e.serve(BASE, embeddings=True, context=4096, embedding_batch=batch):
        for i, r in enumerate(rows, 1):
            vec = e.post("/embedding", {"content": r["prefix"]}, timeout=420)[0][
                "embedding"
            ][-1]
            features.append(vec)
            if i % 20 == 0:
                print("Collected", i, "of", len(rows), flush=True)
    x = np.asarray(features, dtype=np.float64)
    anchor, train = x[: len(protected)], x[len(protected) :]
    weights = e.head(GGUFReader(BASE))
    best = np.full(len(train), -np.inf)
    for offset in range(0, len(weights), 3072):
        logits = (
            train.astype(np.float32)
            @ weights[offset : offset + 3072].astype(np.float32).T
        )
        if offset <= CALL < offset + logits.shape[1]:
            logits[:, CALL - offset] = -np.inf
        best = np.maximum(best, logits.max(axis=1))
    old_gap = train @ weights[CALL].astype(np.float64) - best
    wants = np.array([r["want"] for r in training])
    desired = np.where(wants, np.maximum(0, 8 - old_gap), np.minimum(0, -8 - old_gap))
    # Fit in the nullspace of the protected vectors. The projection leaves their
    # outputs fixed before GGUF rounding, even where the training data conflicts.
    _, values, right = np.linalg.svd(anchor, full_matrices=False)
    basis = right[values > values[0] * 1e-10]
    residual = train - (train @ basis.T) @ basis
    lengths = np.linalg.norm(residual, axis=1)
    if np.any(lengths < 1e-7):
        raise ValueError("Training history is in the protected span")
    unit = residual / lengths[:, None]
    kernel = unit @ unit.T
    kernel.flat[:: len(kernel) + 1] += 0.01
    delta = np.linalg.solve(kernel, desired / lengths) @ unit
    np.testing.assert_allclose(anchor @ delta, 0, atol=1e-6)
    path = DEST / "readout.npz"
    np.savez(path, delta=delta.astype(np.float32), token=CALL, parent_sha=sha)
    diagnostics = dict(
        anchors=len(anchor),
        anchor_rank=len(basis),
        train=len(train),
        raw_correct=int(np.sum((old_gap > 0) == wants)),
        projected_correct=int(np.sum((old_gap + train @ delta > 0) == wants)),
        delta_norm=float(np.linalg.norm(delta)),
        training=[
            dict(
                key=r["key"],
                want=r["want"],
                before=float(before),
                projected=float(after),
            )
            for r, before, after in zip(
                training, old_gap, old_gap + train @ delta, strict=True
            )
        ],
    )
    (DEST / "training.json").write_text(json.dumps(diagnostics, indent=2) + "\n")
    print({k: v for k, v in diagnostics.items() if k != "training"}, flush=True)
    install(path, parent=BASE, parent_sha=sha, model=DEST / "paired.gguf")


if __name__ == "__main__":
    main()
