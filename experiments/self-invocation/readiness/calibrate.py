"""Measure greedy first-token margins on the known regression set."""

import argparse
import json
import math
import experiment as e
from panels import known

OUT = e.OUT / "readiness"
FIT = e.OUT / "selection/action.gguf"
CALL = e.ROWS[0]


def measure(row):
    reply = e.post(
        "/completion",
        dict(
            prompt=row["prefix"],
            n_predict=1,
            temperature=0,
            return_tokens=True,
            cache_prompt=False,
            n_probs=2,
            seed=1,
        ),
        timeout=420,
    )
    top = reply["completion_probabilities"][0]["top_logprobs"]
    ids = [r["id"] for r in top]
    if reply["tokens"] != ids[:1] or len(set(ids)) != 2 or reply["truncated"]:
        raise ValueError("Expected the top two raw greedy candidates")
    # If Action is below second place, lowering its score cannot change the winner.
    gap = None
    if CALL in ids:
        gap = (top[0]["logprob"] - top[1]["logprob"]) * (1 if ids[0] == CALL else -1)
    return dict(
        key=row["key"],
        group=row["group"],
        want=row["want"],
        prior=row["prior"],
        winner=ids[0],
        runner=ids[1],
        gap=gap,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-repair", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    rows = known()
    if args.verify_repair:
        keys = {
            "angles/two/first_edit",
            "angles/single/first_edit",
            "angles/two/ready",
            "tiles/2",
        }
        with e.serve(OUT / "readiness.gguf", context=4096):
            checks = [measure(r) for r in rows if r["key"] in keys]
        (OUT / "repaired-margins.json").write_text(json.dumps(checks, indent=2) + "\n")
        print([(r["key"], r["gap"]) for r in checks])
        return
    with e.serve(FIT, context=4096):
        measurements = [measure(r) for r in rows]
    if any(r["winner"] != r["prior"] for r in measurements):
        raise ValueError("Measurement diverged from archived greedy starts")
    lower = max(
        r["gap"] for r in measurements if not r["want"] and r["gap"] is not None
    )
    upper = min(r["gap"] for r in measurements if r["want"])
    step = math.ceil((lower + 0.5) * 2) / 2
    penalty = (
        max(0.0, step if step < upper else (lower + upper) / 2)
        if lower < upper
        else None
    )
    path = OUT / "calibration.json"
    path.write_text(
        json.dumps(
            dict(lower=lower, upper=upper, penalty=penalty, rows=measurements), indent=2
        )
        + "\n"
    )
    print(
        "Known errors", [r for r in measurements if (r["winner"] == CALL) != r["want"]]
    )
    print("Call margins", lower, upper, "candidate penalty", penalty, flush=True)


if __name__ == "__main__":
    main()
