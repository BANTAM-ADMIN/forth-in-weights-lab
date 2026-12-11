"""Replay the captured repair decisions, changing only Forth's returned token."""

import argparse
import json
from pathlib import Path
import experiment as e
from train import MODEL, OUT


def probe(transcript):
    previous = []
    results = []
    for line in transcript.read_text().splitlines():
        turn = json.loads(line)
        if turn["kind"] != "handoff":
            continue
        previous += turn["input_delta"]
        ids = turn["ids"]
        verdict = ids[-3]
        alternate = {
            e.one(e.vm.RUN): e.one(e.vm.DONE),
            e.one(e.vm.DONE): e.one(e.vm.RUN),
        }[verdict]
        # Sample each continuation independently so these interventions do not
        # change the observed tokens fed into later turns.
        observations = []
        for value, command in [
            (verdict, ids[-2]),
            (alternate, e.ROWS[2] if ids[-2] == e.ROWS[1] else e.ROWS[1]),
        ]:
            response = e.complete(previous + ids[:-3] + [value], 4)
            sample = response["tokens"]
            observations.append(
                dict(
                    verdict=e.TOK.decode([value]),
                    ids=sample,
                    stop=response["stop_type"],
                    text=e.TOK.decode(sample, skip_special_tokens=False),
                    passed=sample == [command, e.ROWS[3]]
                    and response["stop_type"] == "eos",
                )
            )
        results.append(
            dict(
                receipts=turn["receipts"],
                file=turn["file"],
                observed=observations[0],
                swapped=observations[1],
            )
        )
        previous.extend(ids)
    if not results:
        raise ValueError("No captured handoffs")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("transcript", type=Path)
    parser.add_argument("label", choices=["pages", "blocks"])
    args = parser.parse_args()
    with e.serve(MODEL):
        result = probe(args.transcript)
    (OUT / (args.label + "-interventions.json")).write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(
        args.label, [(r["observed"]["passed"], r["swapped"]["passed"]) for r in result]
    )
