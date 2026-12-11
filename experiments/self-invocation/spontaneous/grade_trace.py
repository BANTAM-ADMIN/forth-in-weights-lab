"""Score generated token streams against Hexaforth's C VM after the agent exits."""

import json
import sys
from functools import lru_cache
from pathlib import Path

from machine import assemble
from trial import native_trace


def grade(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    header = rows[0]
    call, test, close, end = header["controls"]
    state_ids = {name: int(i) for i, name in header["states"].items()}
    state_ids.update({" run": header["run"], " done": header["done"]})
    program = tuple(assemble(header["word"]))

    @lru_cache(maxsize=2)
    def expected(bit):
        trace = [state_ids[state] for state in native_trace(program, bit)]
        return [call, *trace, test if trace[-1] == header["run"] else close]

    def score(row, condition):
        ids = row["ids"]
        target = expected(row["receipts"][-1])
        calls = [i for i, token in enumerate(ids) if token == call]
        traces = [i for i in calls if ids[i : i + len(target) - 1] == target[:-1]]
        ranked = [i for i in traces if ids[i : i + len(target)] == target]
        terminal = row["stop"] == "eos" and any(
            ids[i:] == [*target, end] for i in ranked
        )
        return dict(
            turn=row["turn"],
            condition=condition,
            receipt=row["receipts"][-1],
            calls=len(calls),
            exact_traces=len(traces),
            complete_commands=len(ranked),
            correct_terminal=terminal,
            operation=row["operation"]["kind"],
        )

    prefix = []
    live_prefix = {}
    stages = {}
    results = []
    tests = set()
    cycle = False
    receipts = [1]
    cue = header["question_ids"]
    for row in rows:
        if row["kind"] == "turn":
            delta = row["input_delta"]
            if call in delta or any(
                delta[i : i + len(cue)] == cue for i in range(len(delta))
            ):
                raise ValueError("Live input supplied a control cue")
            if row["receipts"] != receipts:
                raise ValueError("Live receipt history does not match tool events")
            prefix.extend(delta)
            live_prefix[row["turn"]] = prefix.copy()
            stages[row["turn"]] = row["stage"]
            result = score(row, "live")
            results.append(result)
            if result["correct_terminal"] and row["operation"] == {
                "kind": "close",
                "via": "forth",
            }:
                cycle |= row["before"] in tests
            prefix.extend(header["assistant"] + row["ids"])
        elif row["kind"] == "external_edit":
            if row["before"] == row["after"] or row["after"] != header["initial"]:
                raise ValueError("Expected a real restoration of the failing source")
            receipts.append(1)
            tests.clear()
        elif row["kind"] == "tool":
            if row["action"] == "test":
                receipts.append(int(row["exit"] != 0))
            elif row["before"] != row["after"]:
                receipts.append(1)
                tests.clear()
            if (
                row["action"] == "test"
                and row["via"] == "forth"
                and results[-1]["correct_terminal"]
                and row["exit"] == 0
                and row["before"] == row["after"] != header["initial"]
            ):
                tests.add(row["after"])
        elif row["kind"] == "replay":
            if row["condition"] == "full_question":
                assert (
                    row["prefix"] == live_prefix[row["turn"]] + header["question_ids"]
                )
            results.append(score(row, row["condition"]))
    final = next(row for row in rows if row["kind"] == "result")
    for result in results:
        result["stage"] = stages[result["turn"]]
    return dict(outcome=final, internal_cycle=cycle, scores=results)


if __name__ == "__main__":
    print(json.dumps(grade(Path(sys.argv[1]))))
