"""Replay the saved selection prefixes with a fitted start and parent continuation."""

import json
from pathlib import Path
import re
import experiment as e

HERE = Path(__file__).resolve().parent
OUT = e.OUT / "first-token"
ARCHIVE = HERE.parent / "selection/evidence.json"
PARENT = e.OUT / "retries/retry.gguf"
FIT = e.OUT / "selection/action.gguf"


def save(path, obj):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(obj, indent=2) + "\n")
    pending.replace(path)


def main():
    OUT.mkdir(exist_ok=True)
    archive = json.loads(ARCHIVE.read_text())
    audit = archive["audit"]
    if (
        e.fingerprint(PARENT) != audit["parent_sha256"]
        or e.fingerprint(FIT) != audit["sha256"]
    ):
        raise ValueError("Checkpoint SHA-256 mismatch")
    old = archive["models"]
    samples = list(zip(old["parent"]["fixed"], old["fitted"]["fixed"], strict=True))
    # Run the same two requests as the live decoder, batched by checkpoint.
    with e.serve(FIT, context=1536):
        first = []
        for parent, fitted in samples:
            if parent["prefix"] != fitted["prefix"]:
                raise ValueError("Unequal archived prefixes")
            reply = e.complete(fitted["prefix"], 1, timeout=420)
            if len(reply["tokens"]) != 1 or reply["stop_type"] not in ("limit", "eos"):
                raise ValueError("Expected exactly one sampled token")
            first.append(reply["tokens"][0])
    rows = []
    with e.serve(PARENT, context=1536):
        for (parent, fitted), token in zip(samples, first, strict=True):
            prefix = fitted["prefix"]
            if token == e.ROWS[3]:
                ids, stop = [token], "eos"
            else:
                reply = e.complete(prefix + [token], 191, timeout=420)
                ids, stop = [token, *reply["tokens"]], reply["stop_type"]
            text = e.TOK.decode(ids, skip_special_tokens=False)
            blocks = re.findall(
                r"(?ms)^```python[ \t]*\n(.+?)^```[ \t]*$",
                text.removesuffix("<|im_end|>"),
            )
            bit = fitted["bit"]
            trace = list(map(e.one, e.trace(e.IDENTITY, [bit])))
            target = [e.ROWS[0], *trace, e.one(" TEST" if bit else " CLOSE"), e.ROWS[3]]
            row = {
                k: fitted[k]
                for k in ["name", "variant", "stage", "needs_edit", "bit", "prefix"]
            }
            row.update(
                ids=ids,
                raw=text,
                stop=stop,
                exact=ids == target and stop == "eos",
                call_tokens=ids.count(e.ROWS[0]),
                next_edit=len(blocks) == 1 and stop == "eos",
                first_matches_fit=token == fitted["ids"][0],
                identical_to_parent=ids == parent["ids"] and stop == parent["stop"],
            )
            rows.append(row)
            save(OUT / "replay.json", rows)
            if len(rows) % 7 == 0:
                print("Replayed", len(rows), "of", len(samples), flush=True)


if __name__ == "__main__":
    main()
