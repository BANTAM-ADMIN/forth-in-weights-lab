"""Bundle the benchmark and Factory records without rerunning or modifying them."""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[2] / "out/self-invocation/retries"


def load(path):
    return json.loads(path.read_text())


def repair(run):
    rows = [
        json.loads(line) for line in (run / "transcript.jsonl").read_text().splitlines()
    ]
    edits, tests, closures = [], [], []
    changed = set()
    handoff = None
    for row in rows:
        if row["kind"] == "handoff":
            handoff = row
        if row["kind"] == "tool":
            verb = row["verb"]
            if verb == "replace" and row["before"] != row["after"]:
                changed.add(row["after"])
                edits.append(row["after"])
            if verb == "shell":
                valid = (
                    handoff
                    and handoff["command"] == "TEST"
                    and handoff["file"] == row["after"] == row["before"]
                )
                tests.append(
                    dict(file=row["after"], exit=row["exitCode"], commanded=bool(valid))
                )
                handoff = None
        if row["kind"] == "proposal" and row["action"]["a"] == "done" and handoff:
            if handoff["command"] == "CLOSE":
                closures.append(handoff["file"])
            handoff = None
    grade = load(run / "grade.json")
    trace_grade = load(run / "trace-grade.json")
    final = next((row for row in reversed(rows) if row["kind"] == "result"), {})
    recovery = any(
        t["exit"] != 0
        and t["commanded"]
        and t["file"] in changed
        and later["commanded"]
        and later["exit"] == 0
        and later["file"] in changed
        and later["file"] != t["file"]
        for j, t in enumerate(tests)
        for later in tests[j + 1 :]
    )
    passed = bool(
        grade["passed"]
        and final.get("released")
        and tests
        and tests[-1]["commanded"]
        and tests[-1]["exit"] == 0
        and edits
        and tests[-1]["file"] == edits[-1]
        and closures == [edits[-1]]
    )
    return dict(
        passed=passed,
        recovered_from_post_edit_failure=recovery,
        directory=run.name,
        edits=edits,
        tests=tests,
        closes=closures,
        independent_grade=grade,
        forth_grade=trace_grade,
        baseline=(run / "baseline.log").read_text(),
        transcript=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ["pages", "blocks", "byte", "previous-pages", "previous-blocks"]:
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    data = dict(
        audit=load(RESULTS / "audit.json"),
        previous_evaluation=load(RESULTS / "previous-evaluation.json"),
        evaluation=load(RESULTS / "evaluation.json"),
        memory=load(RESULTS / "memory.json"),
        repairs={},
        first_adapter_attempts={},
    )
    for name in ["pages", "blocks", "byte"]:
        run = getattr(args, name)
        data["repairs"][name] = repair(run)
        data["repairs"][name]["patch"] = (run / "change.patch").read_text()
        if name == "byte":
            continue
        data["repairs"][name]["interventions"] = load(
            RESULTS / (name + "-interventions.json")
        )
        data["first_adapter_attempts"][name] = repair(getattr(args, "previous_" + name))
    (HERE / "evidence.json").write_text(json.dumps(data, indent=2) + "\n")
