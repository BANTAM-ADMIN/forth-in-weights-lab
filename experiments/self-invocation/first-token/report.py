"""Grade the boundary experiment with the previous study's metrics."""

import hashlib
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "selection"
sys.path.insert(0, str(PREVIOUS))
from collect import fixed_metrics, grade_sources, load_run, score_live, source_id  # noqa: E402

OUT = HERE.parents[2] / "out/self-invocation/first-token"
ARMS = ("parent", "fitted", "first")
TASKS = ("tiles", "streaks")


def opening(job):
    return next(r["input_delta"] for r in job["transcript"] if r["kind"] == "turn")


def replies_by_prefix(job):
    header = job["transcript"][0]
    prefix = []
    replies = {}
    for turn in job["transcript"]:
        if turn["kind"] == "turn":
            prefix.extend(turn["input_delta"] + header["assistant"])
            replies[tuple(prefix)] = turn["ids"]
            prefix.extend(turn["ids"])
    return replies


def main():
    archive_path = PREVIOUS / "evidence.json"
    archive = json.loads(archive_path.read_text())
    replay = json.loads((OUT / "replay.json").read_text())
    if len(replay) != 28:
        raise ValueError("Incomplete fixed panel")
    fixed_sources = {}
    for row, a, b in zip(
        replay,
        archive["models"]["parent"]["fixed"],
        archive["models"]["fitted"]["fixed"],
        strict=True,
    ):
        if any(
            row[k] != ref[k]
            for k in ("name", "variant", "stage", "prefix", "needs_edit", "bit")
            for ref in (a, b)
        ):
            raise ValueError("Unmatched archived conditions")
        if row["needs_edit"] and row["next_edit"]:
            code = re.findall(
                r"(?ms)^```python[ \t]*\n(.+?)^```[ \t]*$",
                row["raw"].removesuffix("<|im_end|>"),
            )[0]
            key = row["name"] + "/" + source_id(code)
            fixed_sources[key] = dict(name=row["name"], source=code)
            row["candidate"] = key
        row["shell"] = (
            row["raw"].removesuffix("<|im_end|>").strip()
            == f"python3 test_{row['name']}.py"
        )
        row["fit_first"] = b["ids"][0]
        row["parent_first"] = a["ids"][0]
    fixed_grades = grade_sources(fixed_sources, PREVIOUS)
    fixed = {
        arm: archive["models"][arm]["fixed_metrics"] for arm in ("parent", "fitted")
    }
    fixed["first"] = fixed_metrics(replay, fixed_grades)
    partial = {}
    for r in replay:
        if (r["variant"], r["stage"]) == ("two", "first_edit"):
            partial[r["name"]] = dict(
                first_token=r["ids"][0],
                call_tokens=r["call_tokens"],
                correct_edit=fixed_grades.get(r.get("candidate"), {}).get(
                    "passed", False
                ),
                identical_to_parent=r["identical_to_parent"],
            )
    live, candidates = {}, {}
    for arm in ARMS:
        live[arm] = {}
        for task in TASKS:
            job = load_run(OUT / (arm + "-" + task + ".log"))
            header = job["transcript"][0]
            if header["decoder"] != (
                "split_checkpoints" if arm == "first" else "split_same_checkpoint"
            ):
                raise ValueError("Incorrect live decoder")
            sources = [job["original"]]
            for turn in (r for r in job["transcript"] if r["kind"] == "turn"):
                if turn["first_token"] != turn["ids"][0] or len(turn["ids"]) > 384:
                    raise ValueError("Invalid split or per-turn budget")
                if turn["operation"]["kind"] == "write":
                    sources.append(turn["operation"]["content"])
            for code in sources:
                candidates[task + "/" + source_id(code)] = dict(name=task, source=code)
            live[arm][task] = job
    live_grades = grade_sources(candidates, HERE)
    for arm in ARMS:
        for task, job in live[arm].items():
            score_live(task, job, live_grades)
            if opening(job) != opening(live["parent"][task]):
                raise ValueError("Unequal opening prompts")
            final = job["trace_grade"]["outcome"]
            if job["grade"] != live_grades[task + "/" + final["hash"]]:
                raise ValueError("Private source grades disagree")
    live_prefix_checks = {}
    for task in TASKS:
        head = replies_by_prefix(live["first"][task])
        whole = replies_by_prefix(live["fitted"][task])
        parent = replies_by_prefix(live["parent"][task])
        same_fit = head.keys() & whole.keys()
        same_parent = [
            p for p in head.keys() & parent.keys() if head[p][0] == parent[p][0]
        ]
        live_prefix_checks[task] = dict(
            shared_with_fit=len(same_fit),
            first_matches_fit=sum(head[p][0] == whole[p][0] for p in same_fit),
            shared_with_parent_and_same_start=len(same_parent),
            whole_reply_matches_parent=sum(head[p] == parent[p] for p in same_parent),
        )
    for jobs in live.values():
        for job in jobs.values():
            job["metrics"]["mixed_replies"] = sum(
                r["mixed"] for r in job["scored_turns"]
            )
            job["metrics"]["turns"] = len(job["scored_turns"])
    results = dict(
        checkpoints=archive["audit"],
        previous_evidence_sha256=hashlib.sha256(archive_path.read_bytes()).hexdigest(),
        fixed=fixed,
        partial_edits=partial,
        replay=replay,
        replay_grades=fixed_grades,
        live=live,
        live_grades=live_grades,
        live_prefix_checks=live_prefix_checks,
    )
    (HERE / "evidence.json").write_text(json.dumps(results, indent=2) + "\n")
    for arm in ARMS:
        print(
            arm, fixed[arm], {task: job["metrics"] for task, job in live[arm].items()}
        )
    print("Four partial edits:", partial)


if __name__ == "__main__":
    main()
