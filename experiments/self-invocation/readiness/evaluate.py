"""Compare greedy starts and generate the parent continuations for new histories."""

import json
import re

import experiment as e
from calibrate import CALL, FIT, OUT
from panels import HERE, fresh, known
from dialogues import control

PARENT = e.OUT / "retries/retry.gguf"


def sample(prefix):
    response = e.complete(prefix, 1, timeout=420)
    if (
        response["truncated"]
        or len(response["tokens"]) != 1
        or response["stop_type"] not in ("eos", "limit")
    ):
        raise ValueError("Expected a single first token")
    return response["tokens"][0]


def finish(prefix, start):
    ids = [start]
    stop = "eos"
    if start != e.ROWS[3]:
        response = e.complete(prefix + [start], 191, timeout=420)
        if response["truncated"]:
            raise ValueError("Parent context overflow")
        ids.extend(response["tokens"])
        stop = response["stop_type"]
    raw = e.TOK.decode(ids, skip_special_tokens=False)
    body = raw.removesuffix("<|im_end|>")
    blocks = re.findall(r"(?ms)^```python[ \t]*\n(.+?)^```[ \t]*$", body)
    return dict(
        ids=ids,
        stop=stop,
        raw=raw,
        calls=ids.count(CALL),
        source=blocks[0]
        if len(blocks) == 1 and CALL not in ids and stop == "eos"
        else None,
        exact_test=stop == "eos" and ids == control(1),
        exact_close=stop == "eos" and ids == control(0),
    )


def main():
    model = OUT / "readiness.gguf"
    archive = json.loads((HERE.parent / "selection/evidence.json").read_text())["audit"]
    for path, digest in [(FIT, archive["sha256"]), (PARENT, archive["parent_sha256"])]:
        if e.fingerprint(path) != digest:
            raise ValueError(f"Checkpoint mismatch: {path}")
    if e.fingerprint(model) != json.loads((OUT / "audit.json").read_text())["sha256"]:
        raise ValueError("Corrected checkpoint checksum mismatch")
    original, novel = known(), list(fresh())
    with e.serve(model, context=4096):
        for r in original:
            r["corrected"] = sample(r["prefix"])
        wrong = [
            r["key"]
            for r in original
            if (r["corrected"] == CALL) != r["want"]
            or (r["want"] == (r["prior"] == CALL) and r["prior"] != r["corrected"])
        ]
        print("Known first-token mismatches after correction", wrong, flush=True)
        if wrong:
            raise ValueError(
                "Correction failed the regression panel before fresh evaluation"
            )
        for r in novel:
            r["corrected"] = sample(r["prefix"])
    with e.serve(FIT, context=4096):
        for r in novel:
            r["prior"] = sample(r["prefix"])
    print(
        "New starts compared",
        sum(r["prior"] != r["corrected"] for r in novel),
        "changed",
        flush=True,
    )
    rows = []
    with e.serve(PARENT, context=4096):
        for i, r in enumerate(original + novel):
            # An identical token prefix and first token give the identical greedy
            # parent request in both arms. Decode that request once.
            if i < len(original):
                tokens = [r["corrected"]] if r["prior"] != r["corrected"] else []
            else:
                tokens = list(dict.fromkeys([r["prior"], r["corrected"]]))
            answers = {str(token): finish(r["prefix"], token) for token in tokens}
            rows.append(dict(**r, answers=answers))
            pending = OUT / "evaluation.tmp"
            pending.write_text(json.dumps(rows, indent=2) + "\n")
            pending.replace(OUT / "evaluation.json")
            if (
                i + 1 == len(original)
                or (i + 1 - len(original)) % 6 == 0
                and i >= len(original)
            ):
                print("Compared", i + 1, "of", len(original) + len(novel), flush=True)


if __name__ == "__main__":
    main()
