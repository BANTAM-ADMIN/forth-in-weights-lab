"""Verify the GGUF bytes and replay the previous checkpoint's exact failed retry."""

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from gguf import GGUFReader
import experiment as e
from protocol import suffix
from train import HERE, MODEL, OUT


def verify():
    tensor = next(t for t in GGUFReader(e.BASE).tensors if t.name == "output.weight")
    step = tensor.data.strides[0]
    with np.load(HERE / "readout.npz", allow_pickle=False) as fitted:
        ids, delta = fitted["tokens"].tolist(), fitted["delta"]
    if ids != e.ROWS or e.fingerprint(e.BASE) != e.BASE_SHA:
        raise ValueError("Wrong readout or base")
    spans = sorted((tensor.data_offset + row * step, j) for j, row in enumerate(ids))
    with e.BASE.open("rb") as base, MODEL.open("rb") as new:
        for start, j in [*spans, (e.BASE.stat().st_size, None)]:
            while (left := start - base.tell()) > 0:
                size = min(8 * 1024 * 1024, left)
                if base.read(size) != new.read(size):
                    raise ValueError("Unexpected bytes near offset " + str(base.tell()))
            if j is not None:
                before = np.frombuffer(base.read(step), dtype=np.float16)
                after = np.frombuffer(new.read(step), dtype=np.float16)
                np.testing.assert_array_equal(
                    after, (before.astype(np.float32) + delta[j]).astype(np.float16)
                )
        if new.read(1):
            raise ValueError("Unexpected trailing data")
    return dict(
        sha256=e.fingerprint(MODEL),
        base_sha256=e.BASE_SHA,
        readout_sha256=e.fingerprint(HERE / "readout.npz"),
        rows=ids,
        coefficients=int(delta.size),
        bytes_outside_rows_identical=True,
    )


def replay():
    q = e.TEST_DECISIONS[0]
    results = []
    with e.serve(MODEL), tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        shutil.copy("/work/fiw/asm.py", root / "asm.py")
        shutil.copy(e.BUNDLE / "test_targets.py", root / "test_targets.py")
        prefix = []
        for i, events in enumerate(([1], [1, 1], [0])):
            prefix += suffix(q, events) if prefix else e.prompt(q, events, e.IDENTITY)
            reply = e.complete(prefix)
            ids = reply["tokens"]
            row = e.score(
                dict(
                    question=q,
                    events=events,
                    word=e.IDENTITY,
                    ids=ids,
                    raw=e.TOK.decode(ids, skip_special_tokens=False),
                    stop=reply["stop_type"],
                ),
                True,
            )
            results.append(row)
            if not row["passed"] or row["command"] != "TEST":
                break
            test = subprocess.run(
                [sys.executable, "test_targets.py"],
                cwd=root,
                capture_output=True,
                text=True,
                timeout=30,
            )
            row.update(test_exit=test.returncode, output=test.stdout + test.stderr)
            if test.returncode != (1 if i == 0 else 0):
                raise RuntimeError("Unexpected state of the historical fixture")
            if i == 0:
                subprocess.run(
                    ["git", "apply", "--no-index", "-p2", str(e.BUNDLE / "fix.patch")],
                    cwd=root,
                    check=True,
                )
            prefix += ids
    return results


if __name__ == "__main__":
    output = dict(weights=verify(), historical_retry=replay())
    (OUT / "audit.json").write_text(json.dumps(output, indent=2) + "\n")
    print(output["weights"])
    print("Historical retry", [r["command"] for r in output["historical_retry"]])
