"""Lower the Action row on the missed history, protecting the other observed starts."""

import argparse
import json
import numpy as np
from gguf import GGUFReader

import experiment as e
from panels import HERE, known
from calibrate import CALL, FIT, OUT
from experiment_selection import install


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--install", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    sha = json.loads((HERE.parent / "selection/evidence.json").read_text())["audit"][
        "sha256"
    ]
    if not args.install:
        calibration = json.loads((OUT / "calibration.json").read_text())
        if calibration["penalty"] is not None:
            raise ValueError("Calibration found a feasible scalar penalty")
        rows = known()
        vectors = []
        # llama-server requires each embedding request to fit in one physical batch.
        batch = max(len(r["prefix"]) for r in rows)
        with e.serve(FIT, embeddings=True, context=4096, embedding_batch=batch):
            for idx, r in enumerate(rows, 1):
                vector = e.post("/embedding", {"content": r["prefix"]}, timeout=420)[0][
                    "embedding"
                ][-1]
                vectors.append(vector)
                if idx % 14 == 0:
                    print("Read", idx, "of", len(rows), "hidden states", flush=True)
        x = np.asarray(vectors, dtype=np.float64)
        w = e.head(GGUFReader(FIT))
        targets = np.zeros(len(x))
        for i, (r, obs) in enumerate(zip(rows, calibration["rows"], strict=True)):
            if r["key"] != obs["key"]:
                raise ValueError("Calibration history mismatch")
            if (obs["winner"] == CALL) == obs["want"]:
                continue
            if obs["want"] or obs["gap"] <= 0:
                raise ValueError("Expected a premature call")
            difference = w[CALL].astype(np.float64) - w[obs["runner"]].astype(
                np.float64
            )
            gap = x[i] @ difference
            if gap <= 0:
                raise ValueError("Hidden state disagrees with the sampled ranking")
            targets[i] = -gap * (1 + 3 / obs["gap"])
            print(r["key"], "raw margin", gap, "sampled margin", obs["gap"], flush=True)
        # The least-squares solution with the smallest L2 norm meets the requested
        # change while preserving the old Action score at every other anchor.
        delta, _, rank, _ = np.linalg.lstsq(x, targets, rcond=1e-10)
        np.testing.assert_allclose(x @ delta, targets, atol=1e-6)
        print(
            "Constraints",
            len(x),
            "rank",
            rank,
            "row delta norm",
            np.linalg.norm(delta),
            flush=True,
        )
        np.savez(
            OUT / "readout.npz",
            delta=delta.astype(np.float32),
            token=CALL,
            parent_sha=sha,
        )
    install(
        HERE / "readout.npz" if args.install else OUT / "readout.npz",
        parent=FIT,
        parent_sha=sha,
        model=OUT / "readiness.gguf",
    )


if __name__ == "__main__":
    main()
