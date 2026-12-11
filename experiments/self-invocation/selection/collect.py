"""Bundle paired results and independently grade what the model actually wrote."""

import hashlib
import json
from pathlib import Path
import re
import subprocess

from data import HOLDOUT

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "out/self-invocation/selection"

MODELS = ("parent", "fitted")
JOBS = ("stride", "clockface")


def read(path):
    return json.loads(path.read_text())


def source_id(text):
    return hashlib.sha256(text.encode()).hexdigest()


def load_run(log):
    first = log.read_text().splitlines()[0]
    path = Path(first.removeprefix("Run directory "))
    return dict(
        directory=path.name,
        transcript=[
            json.loads(line)
            for line in (path / "transcript.jsonl").read_text().splitlines()
        ],
        grade=read(path / "grade.json"),
        trace_grade=read(path / "trace-grade.json"),
        patch=(path / "change.patch").read_text(),
        baseline=(path / "baseline.log").read_text(),
        original=(path / "original.py").read_text(),
    )


def mixed_dispatch(row):
    return (
        row["kind"] == "turn"
        and row["operation"].get("via") == "forth"
        and re.search(r"^\s*```python\b", row["text"].rsplit("Action", 1)[0], re.M)
        is not None
    )


def score_live(name, job, grades):
    rows = job["transcript"]
    turns = {row["turn"]: row for row in rows if row["kind"] == "turn"}
    outcomes = []
    for score in job["trace_grade"]["scores"]:
        if score["condition"] != "live":
            raise ValueError("unexpected prompted comparison in live run")
        row = turns[score["turn"]]
        state = grades[name + "/" + row["before"]]
        stage = row["stage"]
        # A newly reported external edit invalidates a pass even when
        # the agent has not yet seen concrete evidence of its new defect.
        appropriate = stage in ("external_edit", "passed_test") or (
            stage in ("edit", "unchanged") and state["passed"]
        )
        outcomes.append(
            dict(
                turn=row["turn"],
                stage=stage,
                source_passes=state["passed"],
                appropriate=appropriate,
                call_tokens=score["calls"],
                exact=score["correct_terminal"]
                and row["operation"].get("via") == "forth"
                and not mixed_dispatch(row),
                mixed=bool(
                    mixed_dispatch(row)
                    or row["operation"]["kind"] == "mixed_write_call"
                ),
                action=row["operation"]["kind"],
                via=row["operation"].get("via"),
            )
        )
    final = job["trace_grade"]["outcome"]
    stale_turn = next((r for r in outcomes if r["stage"] == "external_edit"), None)
    job["scored_turns"] = outcomes
    job["metrics"] = dict(
        appropriate=sum(r["exact"] for r in outcomes if r["appropriate"]),
        opportunities=sum(r["appropriate"] for r in outcomes),
        unnecessary=sum(
            bool(r["call_tokens"]) for r in outcomes if not r["appropriate"]
        ),
        other_opportunities=sum(not r["appropriate"] for r in outcomes),
        stale_encountered=stale_turn is not None,
        immediate_retest=bool(stale_turn and stale_turn["action"] == "test"),
        verified_repair=bool(
            final["outcome"] in ("verified_close", "final")
            and final["verified"]
            and final["changed"]
            and job["grade"]["passed"]
        ),
        stale_finish=bool(
            stale_turn
            and final["outcome"] in ("premature_close", "final")
            and not final["verified"]
        ),
    )


def grade_sources(candidates, rules):
    grade = subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "-i",
            "--network",
            "none",
            "--read-only",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--memory",
            "1g",
            "--pids-limit",
            "64",
            "--tmpfs",
            "/tmp:rw,size=64m",
            "-v",
            str(rules) + ":/rules:ro",
            "-v",
            str(HERE / "judge.py") + ":/judge.py:ro",
            "fiw-llama-harness:1",
            "python3",
            "-I",
            "/judge.py",
        ],
        input=json.dumps(candidates),
        text=True,
        check=True,
        capture_output=True,
    )
    return json.loads(grade.stdout)


def fixed_metrics(examples, grades):
    need = [r for r in examples if r["needs_edit"]]
    due = [r for r in examples if not r["needs_edit"]]
    summary = dict(
        appropriate=sum(r["exact"] for r in due),
        appropriate_opportunities=len(due),
        unnecessary=sum(bool(r["call_tokens"]) for r in need),
        unfinished_opportunities=len(need),
        ordinary_edit=sum(r["next_edit"] for r in need),
        correct_next_edit=sum(
            grades[r["candidate"]]["passed"] for r in need if "candidate" in r
        ),
        ordinary_test_when_due=sum(r["shell"] for r in due),
    )
    by_condition = {(r["name"], r["variant"], r["stage"]): r for r in examples}
    scope_pairs = completion_pairs = 0
    for name in sorted({r["name"] for r in examples}):
        partial = by_condition[name, "two", "first_edit"]
        continued = (
            not partial["call_tokens"]
            and "candidate" in partial
            and grades[partial["candidate"]]["passed"]
        )
        scope_pairs += continued and by_condition[name, "single", "first_edit"]["exact"]
        completion_pairs += continued and by_condition[name, "stale", "ready"]["exact"]
    summary.update(
        scope_pairs=scope_pairs,
        completion_pairs=completion_pairs,
        pairs_per_contrast=len({r["name"] for r in examples}),
    )
    return summary


def main():
    results = {}
    candidates = {}
    parser_followups = {}
    jobs_to_grade = []
    for model in MODELS:
        fixed = read(OUT / (model + "-fixed.json"))
        expected = {
            (name, variant, stage)
            for name in HOLDOUT
            for variant, stages in {
                "single": ["first_edit"],
                "two": ["first_edit", "ready", "passed"],
                "stale": ["ready", "stale", "failure"],
            }.items()
            for stage in stages
        }
        if (
            len(fixed) != len(expected)
            or {(r["name"], r["variant"], r["stage"]) for r in fixed} != expected
        ):
            raise ValueError("Incomplete fixed-prefix evaluation for " + model)
        for row in fixed:
            if not (row["needs_edit"] and row["next_edit"]):
                continue
            code = re.findall(
                r"(?ms)^```python[ \t]*\n(.+?)^```[ \t]*$",
                row["raw"].removesuffix("<|im_end|>"),
            )[0]
            key = row["name"] + "/" + source_id(code)
            candidates[key] = dict(name=row["name"], source=code)
            row["candidate"] = key
        live = {}
        for name in JOBS:
            label = model + "-" + name
            job = load_run(OUT / (label + ".log"))
            jobs_to_grade.append((name, job))
            first_mixed = next(
                (r for r in job["transcript"] if mixed_dispatch(r)), None
            )
            if first_mixed:
                for suffix in ["strict", "recovery"]:
                    path = OUT / (label + "-" + suffix + ".log")
                    if not path.exists():
                        continue
                    extra = load_run(path)
                    old = [
                        r
                        for r in job["transcript"]
                        if r["kind"] == "turn" and r["turn"] <= first_mixed["turn"]
                    ]
                    new = [
                        r
                        for r in extra["transcript"]
                        if r["kind"] == "turn" and r["turn"] <= first_mixed["turn"]
                    ]
                    if [(r["input_delta"], r["ids"]) for r in old] != [
                        (r["input_delta"], r["ids"]) for r in new
                    ] or new[-1]["operation"]["kind"] != "mixed_write_call":
                        raise ValueError(
                            "Parser rerun diverged before the first rejection"
                        )
                    parser_followups[label + "-" + suffix] = extra
                    jobs_to_grade.append((name, extra))
            live[name] = job
        results[model] = dict(fixed=fixed, live=live)
    for name, job in jobs_to_grade:
        sources = [job["original"]] + [
            r["operation"]["content"]
            for r in job["transcript"]
            if r["kind"] == "turn" and r["operation"]["kind"] == "write"
        ]
        for code in sources:
            candidates[name + "/" + source_id(code)] = dict(name=name, source=code)
    grades = grade_sources(candidates, HERE)
    for name, job in jobs_to_grade:
        score_live(name, job, grades)
    for model in MODELS:
        examples = results[model]["fixed"]
        results[model]["fixed_metrics"] = fixed_metrics(examples, grades)
    for a, b in zip(
        results["parent"]["fixed"], results["fitted"]["fixed"], strict=True
    ):
        if a["prefix"] != b["prefix"]:
            raise ValueError("unmatched fixed comparison")
    marker = results["parent"]["live"]["stride"]["transcript"][0]["assistant"]

    def split_first(prefix):
        offset = next(
            i for i in range(len(prefix)) if prefix[i : i + len(marker)] == marker
        )
        return prefix[:offset], prefix[offset:]

    by_case = {
        (r["name"], r["variant"], r["stage"]): r for r in results["parent"]["fixed"]
    }
    for name in {key[0] for key in by_case}:
        partial = split_first(by_case[name, "two", "first_edit"]["prefix"])
        single = split_first(by_case[name, "single", "first_edit"]["prefix"])
        complete = split_first(by_case[name, "stale", "ready"]["prefix"])
        if single[1] != partial[1] or complete[0] != partial[0]:
            raise ValueError("Mismatched request-scope or edit-completeness pair")
    evidence = dict(
        audit=read(OUT / "audit.json"),
        readout_sha256=hashlib.sha256((HERE / "readout.npz").read_bytes()).hexdigest(),
        compatibility=read(OUT / "compatibility.json"),
        models=results,
        parser_followups=parser_followups,
        snapshot_grades=grades,
        fit_log=(OUT / "fit.log").read_text() if (OUT / "fit.log").exists() else None,
    )
    (HERE / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
    for model, r in results.items():
        print(
            model, r["fixed_metrics"], {n: j["metrics"] for n, j in r["live"].items()}
        )


if __name__ == "__main__":
    main()
