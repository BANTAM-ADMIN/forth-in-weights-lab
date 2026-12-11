"""Remove only the current user cue at the three archived successful handoffs."""

import argparse
import json
from pathlib import Path

import experiment as e

HERE = Path(__file__).resolve().parent
MODEL = e.OUT / "retries/retry.gguf"


def capture():
    previous = json.loads((HERE.parent / "retries/evidence.json").read_text())
    turns = [
        r for r in previous["repairs"]["pages"]["transcript"] if r["kind"] == "handoff"
    ]
    history, outcomes = [], []
    with e.serve(MODEL):
        for n, row in enumerate(turns, 1):
            user = "<|im_start|>user\n"
            boundary = "<|im_end|>\n"
            cue = e.encode(user + row["question"] + boundary)
            delta = row["input_delta"]
            positions = [i for i in range(len(delta)) if delta[i : i + len(cue)] == cue]
            if len(positions) != 1:
                raise ValueError("Could not isolate the current user message")
            i = positions[0]
            for condition, replacement in [
                ("original", cue),
                ("empty_user", e.encode(user + boundary)),
                ("no_user", []),
            ]:
                prefix = history + delta[:i] + replacement + delta[i + len(cue) :]
                reply = e.complete(prefix, 24)
                ids = reply["tokens"]
                expected = [
                    e.ROWS[0],
                    *map(e.one, e.trace(e.IDENTITY, row["receipts"])),
                    e.one(" " + row["command"]),
                    e.ROWS[3],
                ]
                outcomes.append(
                    dict(
                        turn=n,
                        condition=condition,
                        receipts=row["receipts"],
                        prefix=prefix,
                        ids=ids,
                        text=e.TOK.decode(ids, skip_special_tokens=False),
                        stop=reply["stop_type"],
                        attempts=ids.count(e.ROWS[0]),
                        passed=ids == expected and reply["stop_type"] == "eos",
                    )
                )
            history.extend(delta + row["ids"])
    return outcomes


def force_call(transcripts):
    output = []
    with e.serve(MODEL):
        for transcript in transcripts:
            rows = [json.loads(line) for line in transcript.read_text().splitlines()]
            assistant = rows[0]["assistant"]
            history = []
            for row in rows:
                if row["kind"] != "turn":
                    continue
                history.extend(row["input_delta"] + assistant)
                if row["stage"] in ("edit", "passed_test", "failed_test"):
                    prefix = history + [e.ROWS[0]]
                    if len(prefix) + 24 > 512:
                        raise ValueError(
                            "Probe exceeds the diagnostic server's context"
                        )
                    reply = e.complete(prefix, 24)
                    ids = reply["tokens"]
                    trace = e.trace(e.IDENTITY, row["receipts"])
                    command = " TEST" if trace[-1] == e.vm.RUN else " CLOSE"
                    expected = [*map(e.one, trace), e.one(command), e.ROWS[3]]
                    output.append(
                        dict(
                            turn=row["turn"],
                            condition="forced_call",
                            run=transcript.parent.name,
                            stage=row["stage"],
                            receipts=row["receipts"],
                            prefix=prefix,
                            ids=ids,
                            text=e.TOK.decode(ids, skip_special_tokens=False),
                            stop=reply["stop_type"],
                            passed=ids == expected and reply["stop_type"] == "eos",
                        )
                    )
                history.extend(row["ids"])
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force-call", nargs="+", type=Path, metavar="TRANSCRIPT")
    args = parser.parse_args()
    output = force_call(args.force_call) if args.force_call else capture()
    filename = "forced.json" if args.force_call else "archived.json"
    dest = e.OUT / "spontaneous"
    dest.mkdir(exist_ok=True)
    (dest / filename).write_text(json.dumps(output, indent=2) + "\n")
    for row in output:
        print(row["turn"], row["condition"], row["passed"], repr(row["text"]))
