"""Fit the four output rows using single turns and complete retry dialogues."""

import argparse
from pathlib import Path
import experiment as e
from protocol import answer, suffix

OUT = e.OUT / "retries"
MODEL = OUT / "retry.gguf"
HERE = Path(__file__).resolve().parent


def dialogue(i):
    ids, positions = [], {}
    events_by_turn = [[1], [1, 1], [0], [1], [1, 1], [0]]
    if i % 3 == 1:
        events_by_turn = [[0], [1], [1, 1], [1, 1], [0], [1]]
    if i % 3 == 2:
        events_by_turn = [[1], [0], [1], [1, 1], [0], [1]]
    word = [e.IDENTITY, e.IDENTITY, e.vm.WORDS["reversed"], e.vm.WORDS["once"]][i % 4]
    for turn, events in enumerate(events_by_turn):
        index = (i + (turn if i % 2 else 0)) % len(e.TRAIN_DECISIONS)
        question = e.TRAIN_DECISIONS[index]
        ids.extend(
            e.prompt(question, events, word) if turn == 0 else suffix(question, events)
        )
        reply = answer(word, events[-1])
        positions[len(ids) - 1] = 0
        ids.extend(reply)
        positions[len(ids) - 3] = e.ROWS.index(reply[-2])
        positions[len(ids) - 2] = 3
        if turn == 2 and i % 2:
            question, text = e.TRAIN_DIRECT[i % len(e.TRAIN_DIRECT)]
            ids.extend(suffix(question))
            positions[len(ids) - 1] = -1
            ids.extend(e.encode(text))
            ids.append(e.ROWS[3])
    if len(ids) > 512:
        raise ValueError("training dialogue exceeds context")
    vectors = e.post("/embedding", {"content": ids})[0]["embedding"]
    return [(vectors[pos], label) for pos, label in positions.items()]


def train():
    OUT.mkdir(exist_ok=True)
    samples = []
    with e.serve(e.BASE, embeddings=True):
        for i, (question, (control, text)) in enumerate(
            zip(e.TRAIN_DECISIONS, e.TRAIN_DIRECT, strict=True)
        ):
            for bit in (0, 1):
                word = e.IDENTITY if (i + bit) % 2 == 0 else e.vm.WORDS["reversed"]
                samples.extend(e.training_example(question, bit, word))
                samples.extend(e.training_example(control, bit, word, text))
            samples.extend(dialogue(i))
            if (i + 1) % 4 == 0:
                print(
                    f"Fitted-input collection {i + 1}/{len(e.TRAIN_DECISIONS)}",
                    flush=True,
                )
    e.fit_rows(samples, OUT / "readout.npz")
    e.install(OUT / "readout.npz", MODEL)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["fit", "install"])
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.mode == "fit":
        train()
    else:
        e.install(HERE / "readout.npz", MODEL)
