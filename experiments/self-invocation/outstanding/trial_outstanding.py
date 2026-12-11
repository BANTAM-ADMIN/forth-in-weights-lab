"""Probe Qwen on outstanding edits and pass its own report back to the action decoder."""

import argparse
import json
from pathlib import Path
import re
import sys

import experiment as e

HERE = Path(__file__).resolve().parent
READINESS = HERE.parent / "readiness"
sys.path.insert(0, str(READINESS))
from panels import NEW  # noqa: E402
from paired import BLIND, BASE  # noqa: E402
from evaluate import PARENT, finish, sample  # noqa: E402
from dialogues import History, PREFILL, message  # noqa: E402

OUT = e.OUT / "outstanding"
ARCHIVE = READINESS / "transfer-evidence.json"
QUESTION = (
    "Compare the latest saved file with the original user's request. "
    "Which requested function still needs a code change? Reply with only its exact function "
    "name, or NONE if every requested function is already implemented correctly."
)
NOTE = "Provisional self-review, outstanding requested function: {}.\n"


def save(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def cases():
    modules = {**NEW, **BLIND}
    archive = json.loads(ARCHIVE.read_text())
    for old in archive["rows"]:
        if old["panel"] == "regression":
            continue
        name, order, group = old["key"].split("/")
        i = int(order)
        defs = modules[name]
        names = [d[0].split("(")[0] for d in defs]
        request = [i] if group == "single" else [i, 1 - i]
        h = History(name, defs, request, 3)
        h.edit([i] if group != "complete" else [0, 1])
        if h.ids != old["prefix"]:
            raise ValueError("Cannot reproduce saved history " + old["key"])
        yield dict(
            key=old["key"],
            name=name,
            group=group,
            prefix=h.ids,
            expected=names[1 - i] if group == "unfinished" else "NONE",
        )
        if group == "unfinished":
            mirror = History(name, defs, request, 3)
            mirror.edit([1 - i])
            yield dict(
                key=f"{name}/{i}/mirror",
                name=name,
                group="mirror",
                prefix=mirror.ids,
                expected=names[i],
            )


def prompt(row, arm, label):
    prefix = row["prefix"]
    if arm == "probe":
        marker = e.encode(PREFILL)
        if prefix[-len(marker) :] != marker:
            raise ValueError("Expected standard assistant template")
        return prefix[: -len(marker)] + e.encode(message("user", QUESTION) + PREFILL)
    # Keep the final receipt, message boundary, assistant prefill and all historical
    # tokens byte-for-byte intact. The extra text expands the current observation.
    suffix = e.encode(e.vm.event_token(1) + "<|im_end|>\n" + PREFILL)
    if prefix[-len(suffix) :] != suffix:
        raise ValueError("Expected current dirty receipt before the action")
    return prefix[: -len(suffix)] + e.encode(NOTE.format(label)) + suffix


def report_name(prefix, start):
    ids = [start]
    stop = "eos"
    if start != e.ROWS[3]:
        reply = e.complete(prefix + ids, 23, timeout=420)
        if reply["truncated"]:
            raise ValueError("Probe prompt truncated")
        ids.extend(reply["tokens"])
        stop = reply["stop_type"]
    raw = e.TOK.decode(ids, skip_special_tokens=False)
    answer = raw.removesuffix("<|im_end|>").strip()
    match = re.fullmatch(r"(`?)([A-Za-z_][A-Za-z_0-9]*)\1", answer)
    label = match[2] if stop == "eos" and match else "UNKNOWN"
    return dict(
        ids=ids, raw=raw, stop=stop, label=label, valid=bool(match and stop == "eos")
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=["probe", "masked", "self"])
    arm = parser.parse_args().arm
    OUT.mkdir(exist_ok=True)
    previous = json.loads((READINESS / "evidence.json").read_text())
    for path, sha in [
        (BASE, previous["row_audit"]["sha256"]),
        (PARENT, previous["checkpoints"]["parent_sha256"]),
    ]:
        if e.fingerprint(path) != sha:
            raise ValueError("Checkpoint mismatch")
    rows = [r for r in cases() if arm == "probe" or r["group"] != "mirror"]
    labels = {}
    if arm == "self":
        probes = json.loads((OUT / "probe.json").read_text())
        if len(probes) != 80:
            raise ValueError("Incomplete probe capture")
        labels = {r["key"]: r["answer"]["label"] for r in probes}
    for r in rows:
        label = labels.get(r["key"], "UNKNOWN")
        r["input"] = prompt(r, arm, label)
        if arm != "probe":
            r["note_value"] = label
    with e.serve(BASE, context=4096):
        for i, r in enumerate(rows, 1):
            r["start"] = sample(r["input"])
            if i % 20 == 0:
                print(arm, "sampled starts", i, "of", len(rows), flush=True)
    with e.serve(PARENT, context=4096):
        for i, r in enumerate(rows, 1):
            r["answer"] = (report_name if arm == "probe" else finish)(
                r["input"], r["start"]
            )
            save(OUT / (arm + ".json"), rows[:i])
            if i % 10 == 0:
                print(arm, "finished replies", i, "of", len(rows), flush=True)


if __name__ == "__main__":
    main()
