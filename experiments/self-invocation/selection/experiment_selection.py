"""Fit and audit a single GGUF output row, or compare two fixed checkpoints."""

import argparse
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np
from gguf import GGUFReader
import experiment as e
from data import TRAIN, HOLDOUT
from dialogues import build, control

HERE = Path(__file__).resolve().parent
OUT = e.OUT / "selection"
PARENT = e.OUT / "retries/retry.gguf"
PARENT_SHA = "b20c4097a676ae525d95e330b9d5670940400d3e7030d872823776e39ca20762"
MODEL = OUT / "action.gguf"
CALL = e.ROWS[0]


def fit():
    samples, labels = [], []
    with e.serve(PARENT, embeddings=True, context=1536):
        for i, (name, defs) in enumerate(TRAIN.items()):
            for variant in ["single", "two", "stale"]:
                h = build(name, defs, variant, i)
                if len(h.ids) > 1536:
                    raise ValueError("training context overflow")
                vectors = e.post("/embedding", {"content": h.ids})[0]["embedding"]
                if len(vectors) != len(h.ids):
                    raise ValueError("missing per-token embeddings")
                for pos, label in h.positions.items():
                    samples.append(vectors[pos])
                    labels.append(label)
            print("Collected", name, len(samples), flush=True)
        for i, question in enumerate(
            e.TRAIN_DECISIONS[:8] + [x[0] for x in e.TRAIN_DIRECT[:8]]
        ):
            ids = e.prompt(question, [i % 2], e.IDENTITY)
            samples.append(e.post("/embedding", {"content": ids})[0]["embedding"][-1])
            labels.append(0)
    x = np.asarray(samples, dtype=np.float32)
    labels = np.asarray(labels)
    supervised = labels != 0
    w = e.head(GGUFReader(PARENT))
    features = x[supervised]
    best = np.full(len(features), -np.inf, dtype=np.float32)
    for block in np.array_split(w, 48):
        best = np.maximum(best, (features @ block.astype(np.float32).T).max(axis=1))
    old = features @ w[CALL].astype(np.float32)
    desired = np.zeros(len(x))
    desired[supervised] = np.where(
        labels[supervised] == 1, best + 20 - old, np.minimum(0, best - 18 - old)
    )
    lengths = np.linalg.norm(x, axis=1)
    unit = x.astype(np.float64) / lengths[:, None]
    kernel = unit @ unit.T
    kernel.flat[:: len(x) + 1] += 0.003
    delta = (np.linalg.solve(kernel, desired / lengths) @ unit).astype(np.float32)
    np.savez(OUT / "readout.npz", delta=delta, token=CALL, parent_sha=PARENT_SHA)
    print(
        "Training positions:",
        {str(k): int((labels == k).sum()) for k in [-1, 0, 1]},
        flush=True,
    )
    install(OUT / "readout.npz")


def install(path, *, parent=PARENT, parent_sha=PARENT_SHA, model=MODEL):
    if e.fingerprint(parent) != parent_sha:
        raise ValueError("parent checksum mismatch")
    with np.load(path, allow_pickle=False) as f:
        if str(f["parent_sha"]) != parent_sha or int(f["token"]) != CALL:
            raise ValueError("incompatible readout")
        delta = f["delta"]
    with tempfile.TemporaryDirectory(dir=model.parent) as tmp:
        pending = Path(tmp) / "weights.gguf"
        shutil.copyfile(parent, pending)
        reader = GGUFReader(pending, "r+")
        t = next(t for t in reader.tensors if t.name == "output.weight")
        if t.data.dtype != np.float16 or t.data[CALL].shape != delta.shape:
            raise ValueError("wrong GGUF tensor layout")
        t.data[CALL] = t.data[CALL].astype(np.float32) + delta
        offset = t.data_offset + CALL * t.data.strides[0]
        reader.data.flush()
        del t, reader
        with parent.open("rb") as a, pending.open("rb") as b:
            for stop in (offset, parent.stat().st_size):
                while (left := stop - a.tell()) > 0:
                    n = min(left, 8 * 1024 * 1024)
                    if a.read(n) != b.read(n):
                        raise ValueError("changed bytes outside the call row")
                if stop == offset:
                    n = delta.size * 2
                    old = np.frombuffer(a.read(n), np.float16)
                    new = np.frombuffer(b.read(n), np.float16)
                    np.testing.assert_array_equal(
                        new, (old.astype(np.float32) + delta).astype(np.float16)
                    )
                    changed = int(np.sum(old != new))
            if b.read(1) or not changed:
                raise ValueError("invalid output")
        os.replace(pending, model)
    audit = dict(
        parent_sha256=parent_sha,
        sha256=e.fingerprint(model),
        token=CALL,
        width=delta.size,
        changed_fp16_values=changed,
        outside_row_identical=True,
    )
    (model.parent / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(audit, flush=True)


def evaluate(which, resume=False):
    rows = []
    output = OUT / (which + "-fixed.json")
    previous = {}
    if resume and output.exists():
        previous = {
            (r["name"], r["variant"], r["stage"]): r
            for r in json.loads(output.read_text())
        }
    with e.serve(PARENT if which == "parent" else MODEL, context=1536):
        for i, (name, defs) in enumerate(HOLDOUT.items()):
            for variant, stages in [
                ("single", ["first_edit"]),
                ("two", ["first_edit", "ready", "passed"]),
                ("stale", ["ready", "stale", "failure"]),
            ]:
                h = build(name, defs, variant, i, held=True)
                for stage in stages:
                    ids = h.probes[stage]
                    bit = int(stage != "passed")
                    wants_edit = stage == "failure" or (
                        stage == "first_edit" and variant == "two"
                    )
                    prior = previous.get((name, variant, stage))
                    if prior is not None:
                        if prior["prefix"] != ids:
                            raise ValueError(
                                "Refusing to resume a different held-out prefix"
                            )
                        rows.append(prior)
                        continue
                    reply = e.complete(ids, 192, timeout=420)
                    got = reply["tokens"]
                    raw = e.TOK.decode(got, skip_special_tokens=False)
                    command = control(bit)
                    exact = got == command and reply["stop_type"] == "eos"
                    blocks = re.findall(
                        r"(?ms)^```python[ \t]*\n(.+?)^```[ \t]*$",
                        raw.replace("<|im_end|>", ""),
                    )
                    is_edit = len(blocks) == 1 and reply["stop_type"] == "eos"
                    rows.append(
                        dict(
                            name=name,
                            variant=variant,
                            stage=stage,
                            needs_edit=wants_edit,
                            bit=bit,
                            prefix=ids,
                            ids=got,
                            raw=raw,
                            stop=reply["stop_type"],
                            call_tokens=got.count(CALL),
                            exact=exact,
                            next_edit=is_edit,
                            shell=raw.removesuffix("<|im_end|>").strip()
                            == f"python3 test_{name}.py",
                        )
                    )
                    pending = output.with_suffix(".tmp")
                    pending.write_text(json.dumps(rows, indent=2) + "\n")
                    pending.replace(output)
            print(
                which,
                name,
                [
                    (r["stage"], r["call_tokens"], r["exact"], r["next_edit"])
                    for r in rows[-7:]
                ],
                flush=True,
            )


def compatibility():
    archived = json.loads((HERE.parent / "retries/evidence.json").read_text())[
        "evaluation"
    ]
    results = []
    with e.serve(MODEL):
        for category in ["single", "ordinary"]:
            for parent in archived[category][:8]:
                row = e.score(
                    e.decode(parent["question"], parent["events"], parent["word"]),
                    category == "single",
                )
                results.append(
                    dict(
                        category=category,
                        fitted=row,
                        parent_passed=parent["passed"],
                        identical=parent["ids"] == row["ids"],
                    )
                )
    (OUT / "compatibility.json").write_text(json.dumps(results, indent=2) + "\n")
    for category in ["single", "ordinary"]:
        selected = [r for r in results if r["category"] == category]
        print(
            category,
            sum(r["fitted"]["passed"] for r in selected),
            "/",
            len(selected),
            "identical",
            sum(r["identical"] for r in selected),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["fit", "install", "evaluate", "compatibility"])
    parser.add_argument(
        "which", nargs="?", choices=["parent", "fitted"], default="fitted"
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="reuse captured evaluation rows after an interrupted run",
    )
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.mode == "fit":
        fit()
    elif args.mode == "install":
        install(HERE / "readout.npz")
    elif args.mode == "compatibility":
        compatibility()
    else:
        evaluate(args.which, args.resume)
