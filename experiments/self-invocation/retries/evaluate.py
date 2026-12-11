"""Compare checkpoints with the model's actual prior replies retained verbatim."""

import argparse
import json
from protocol import DECISIONS, INFORMATION, suffix
import experiment as e
from train import HERE, OUT, MODEL


def sequence(index):
    question = DECISIONS[index]
    # New combinations of receipts, with an unrelated question mid-conversation.
    return [
        (question, [0, 1]),
        (question, [1, 1]),
        (INFORMATION[index], []),
        (DECISIONS[(index + 1) % len(DECISIONS)], [1, 0]),
        (question, [0, 1]),
        (question, [0]),
    ]


def dialogue(index):
    prefix, rows = [], []
    for question, events in sequence(index):
        incoming = (
            suffix(question, events)
            if prefix
            else e.prompt(question, events, e.IDENTITY)
        )
        prefix.extend(incoming)
        reply = e.complete(prefix, 48 if not events else 24)
        ids = reply["tokens"]
        row = dict(
            question=question,
            events=events or [1],
            word=e.IDENTITY,
            ids=ids,
            raw=e.TOK.decode(ids, skip_special_tokens=False),
            stop=reply["stop_type"],
        )
        graded = e.score(row, bool(events))
        # The template needs a boundary if an ordinary answer exhausts its budget.
        boundary = ids[-1:] != [e.ROWS[3]]
        rows.append(
            dict(
                **graded,
                received_events=events,
                input_delta=incoming,
                appended_boundary=boundary,
            )
        )
        prefix.extend(ids)
        if boundary:
            prefix.append(e.ROWS[3])
    return rows


def evaluate(previous):
    checkpoint = e.FITTED if previous else MODEL
    path = OUT / ("previous-evaluation.json" if previous else "evaluation.json")
    baseline = json.loads((HERE.parent / "evidence.json").read_text())["models"][
        "original"
    ]["cases"]
    results = dict(dialogues=[], ordinary=[], single=[], swaps=[])

    def save():
        path.write_text(json.dumps(results, indent=2) + "\n")

    with e.serve(checkpoint):
        for i in range(len(DECISIONS)):
            turns = dialogue(i)
            results["dialogues"].append(turns)
            save()
            print(
                "Held-out conversation", i + 1, [r["passed"] for r in turns], flush=True
            )
        if previous:
            return
        for old in baseline:
            row = e.score(
                e.decode(old["question"], old["events"], old["word"]), old["decision"]
            )
            if old["decision"]:
                results["single"].append(row)
                if len(results["single"]) <= 6:
                    results["swaps"].append(e.swap_verdict(row))
            else:
                results["ordinary"].append(
                    dict(**row, identical_to_base=old["ids"] == row["ids"])
                )
            save()
    for name in ["single", "swaps", "ordinary"]:
        print(name, sum(r["passed"] for r in results[name]), "/", len(results[name]))
    print(
        "Ordinary identical to base",
        sum(r["identical_to_base"] for r in results["ordinary"]),
    )
    e.carry(checkpoint, OUT / "memory.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--previous", action="store_true")
    evaluate(parser.parse_args().previous)
