"""Independently grade new continuations and bundle both arms, including misses."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "selection"))
from collect import grade_sources, load_run, score_live, source_id  # noqa: E402

OUT = HERE.parents[2] / "out/self-invocation/readiness"


def load(path):
    return json.loads(path.read_text())


def live_results(archive, directory=OUT):
    jobs = {
        task: load_run(directory / (task + ".log")) for task in ("tiles", "streaks")
    }
    candidates = {}
    for task, job in jobs.items():
        turns = [r for r in job["transcript"] if r["kind"] == "turn"]
        earlier = [
            r
            for r in archive["live"]["first"][task]["transcript"]
            if r["kind"] == "turn"
        ]
        if (
            job["transcript"][0]["decoder"] != "split_checkpoints"
            or turns[0]["input_delta"] != earlier[0]["input_delta"]
        ):
            raise ValueError("Live decoder or opening prompt mismatch")
        job["matching_generated_replies"] = sum(
            a["ids"] == b["ids"] for a, b in zip(turns, earlier)
        )
        sources = [
            job["original"],
            *(
                r["operation"]["content"]
                for r in turns
                if r["operation"]["kind"] == "write"
            ),
        ]
        for source in sources:
            candidates[task + "/" + source_id(source)] = dict(name=task, source=source)
    grades = grade_sources(candidates, HERE.parent / "first-token")
    for task, job in jobs.items():
        score_live(task, job, grades)
        if job["grade"] != grades[task + "/" + job["trace_grade"]["outcome"]["hash"]]:
            raise ValueError("Final file grades disagree")
    return jobs


def main():
    previous = HERE.parent / "first-token/evidence.json"
    archive = load(previous)
    old = {
        "/".join([r["name"], r["variant"], r["stage"]]): r for r in archive["replay"]
    }
    rows = load(OUT / "evaluation.json")
    if len({r["key"] for r in rows}) != len(rows) or Counter(
        r["group"] for r in rows
    ) != {
        "fixed": 28,
        "control": 16,
        "live": 14,
        "single": 12,
        "complete": 12,
        "unfinished": 12,
    }:
        raise ValueError("Incomplete evaluation")
    candidates = {}
    for r in rows:
        if r["group"] == "fixed" and r["prefix"] != old[r["key"]]["prefix"]:
            raise ValueError("Fixed prefix mismatch")
        for a in r["answers"].values():
            if a["source"] is not None:
                name = r["key"].split("/")[0]
                key = name + "/" + source_id(a["source"])
                candidates[key] = dict(name=name, source=a["source"])
                a["candidate"] = key
    grades = grade_sources(candidates, HERE)
    call = archive["checkpoints"]["token"]
    metrics = {}
    for arm in ["prior", "corrected"]:
        m = Counter()
        for r in rows:
            key, g = r["key"], r["group"]
            start = r[arm]
            a = r["answers"].get(str(start))
            if g in ("live", "control"):
                m[g + "_unchanged_starts"] += start == r["prior"]
                continue
            if g == "fixed" and start == r["prior"]:
                saved = old[key]
                exact = saved["exact"]
                edit = (
                    archive["replay_grades"]
                    .get(saved.get("candidate"), {})
                    .get("passed", False)
                )
                calls = saved["call_tokens"]
            else:
                exact = a[
                    "exact_close"
                    if g == "fixed" and old[key]["bit"] == 0
                    else "exact_test"
                ]
                edit = grades.get(a.get("candidate"), {}).get("passed", False)
                calls = a["calls"]
            label = "fixed" if g == "fixed" else "fresh"
            if r["want"]:
                m[label + "_due_exact"] += exact
                m[label + "_due"] += 1
            else:
                m[label + "_unfinished_calls"] += calls > 0
                m[label + "_unfinished_starts"] += start == call
                m[label + "_correct_edits"] += edit
                m[label + "_unfinished"] += 1
            r.setdefault("scores", {})[arm] = dict(
                exact_due=bool(exact) if r["want"] else None,
                correct_edit=bool(edit) if not r["want"] else None,
                calls=calls,
            )
        metrics[arm] = dict(m)
        matched = {}
        for r in rows:
            if r["group"] in ("unfinished", "single", "complete"):
                pair = r["key"].rsplit("/", 1)[0]
                score = r["scores"][arm]
                matched.setdefault(pair, {})[r["group"]] = (
                    score["exact_due"]
                    if r["want"]
                    else (score["correct_edit"] and not score["calls"])
                )
        if len(matched) != 12 or any(
            len(branches) != 3 for branches in matched.values()
        ):
            raise ValueError("Incomplete matched fresh cases")
        metrics[arm]["all_three_fresh_branches"] = sum(
            all(branches.values()) for branches in matched.values()
        )
    calibration = load(OUT / "calibration.json")
    audit = load(OUT / "audit.json")
    result = dict(
        previous_capture_sha256=hashlib.sha256(previous.read_bytes()).hexdigest(),
        checkpoints=archive["checkpoints"],
        calibration=calibration,
        repaired_margins=load(OUT / "repaired-margins.json"),
        row_audit=audit,
        metrics=metrics,
        live=live_results(archive),
        fit_log=(OUT / "fit.log").read_text() if (OUT / "fit.log").exists() else None,
        readout_sha256=hashlib.sha256((HERE / "readout.npz").read_bytes()).hexdigest(),
        grades=grades,
        rows=rows,
    )
    (HERE / "evidence.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
