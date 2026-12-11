"""Free-decode the blind controls and evaluate the model fitted on paired histories."""

import argparse
import json

import experiment as e
from panels import HERE, matched
from calibrate import FIT, OUT
from evaluate import PARENT, finish, sample
from paired import BASE, BLIND, DEST


def load(path):
    return json.loads(path.read_text())


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def baseline():
    rows = list(matched(BLIND))
    audit = load(HERE.parent / "selection/evidence.json")["audit"]
    for field, path, digest in [
        ("prior", FIT, audit["sha256"]),
        ("corrected", BASE, load(OUT / "audit.json")["sha256"]),
    ]:
        if e.fingerprint(path) != digest:
            raise ValueError("Baseline checkpoint mismatch")
        with e.serve(path, context=4096):
            for r in rows:
                r[field] = sample(r["prefix"])
    if e.fingerprint(PARENT) != audit["parent_sha256"]:
        raise ValueError("Continuation checkpoint mismatch")
    with e.serve(PARENT, context=4096):
        for i, r in enumerate(rows, 1):
            r["answers"] = {
                str(token): finish(r["prefix"], token)
                for token in dict.fromkeys([r["prior"], r["corrected"]])
            }
            save(DEST / "blind-controls.json", rows[:i])
    print("Blind control streams complete", len(rows), flush=True)


def evaluate():
    rows = load(OUT / "evaluation.json")
    blind = load(DEST / "blind-controls.json")
    if len(rows) != 94 or len(blind) != 24:
        raise ValueError("Incomplete prior capture")
    for r in rows:
        r["panel"] = (
            "diagnostic"
            if r["group"] in ("single", "complete", "unfinished")
            else "regression"
        )
    for r in blind:
        r["panel"] = "blind"
    rows += blind
    model = DEST / "paired.gguf"
    if e.fingerprint(model) != load(DEST / "audit.json")["sha256"]:
        raise ValueError("Paired-model checkpoint mismatch")
    with e.serve(model, context=4096):
        for i, r in enumerate(rows, 1):
            r["paired"] = sample(r["prefix"])
            if i == 58:
                print(
                    "Changed protected starts",
                    [z["key"] for z in rows[:i] if z["paired"] != z["corrected"]],
                    flush=True,
                )
    with e.serve(PARENT, context=4096):
        for i, r in enumerate(rows, 1):
            token = r["paired"]
            if str(token) not in r["answers"] and (
                r["panel"] != "regression" or token != r["prior"]
            ):
                r["answers"][str(token)] = finish(r["prefix"], token)
            save(DEST / "evaluation.json", rows[:i])
    print("Compared", len(rows), "prefixes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["baseline", "evaluate"])
    args = parser.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    if args.stage == "baseline":
        baseline()
    else:
        evaluate()
