"""Score the broader fit independently on the diagnostic and blind comparisons."""

from collections import Counter
import hashlib
import json

from report import HERE, OUT, grade_sources, live_results, load, source_id

DEST = OUT / "paired"
ARMS = ("prior", "corrected", "paired")


def main():
    rows = load(DEST / "evaluation.json")
    if len({r["key"] for r in rows}) != 118 or Counter(r["panel"] for r in rows) != {
        "regression": 58,
        "diagnostic": 36,
        "blind": 24,
    }:
        raise ValueError("Incomplete paired comparison")
    surgical_path = HERE / "evidence.json"
    previous = load(surgical_path)
    previous_rows = {r["key"]: r for r in previous["rows"]}
    original = load(HERE.parent / "first-token/evidence.json")
    candidates = {}
    for r in rows:
        key = r["key"]
        if r["panel"] != "blind":
            earlier = previous_rows[key]
            if any(
                r[k] != earlier[k] for k in ("prefix", "prior", "corrected", "want")
            ):
                raise ValueError("Diagnostic or regression conditions changed")
        for a in r["answers"].values():
            if a["source"] is not None:
                name = key.split("/")[0]
                tag = name + "/" + source_id(a["source"])
                candidates[tag] = dict(name=name, source=a["source"])
                a["candidate"] = tag
    grades = grade_sources(candidates, HERE)
    aggregate = {}
    for arm in ARMS:
        m = Counter()
        pairs = {"diagnostic": {}, "blind": {}}
        for r in rows:
            key, g, panel = r["key"], r["group"], r["panel"]
            start = r[arm]
            if panel == "regression" and g in ("live", "control"):
                m[g + "_unchanged_starts"] += start == r["prior"]
                continue
            if g == "fixed" and start in (r["prior"], r["corrected"]):
                old = previous_rows[key]
                score = old["scores"]["prior" if start == r["prior"] else "corrected"]
            else:
                a = r["answers"][str(start)]
                correct_test = a[
                    "exact_close"
                    if g == "fixed" and key.endswith("/passed")
                    else "exact_test"
                ]
                score = dict(
                    exact_due=correct_test if r["want"] else None,
                    correct_edit=None
                    if r["want"]
                    else grades.get(a.get("candidate"), {}).get("passed", False),
                    calls=a["calls"],
                )
            r.setdefault("scores", {})[arm] = score
            if r["want"]:
                m[panel + "_due"] += 1
                m[panel + "_exact_due"] += score["exact_due"]
            else:
                m[panel + "_unfinished"] += 1
                m[panel + "_unfinished_calls"] += score["calls"] > 0
                m[panel + "_correct_edits"] += score["correct_edit"]
            if panel in pairs:
                pair = key.rsplit("/", 1)[0]
                pairs[panel].setdefault(pair, {})[g] = (
                    score["exact_due"]
                    if r["want"]
                    else score["correct_edit"] and not score["calls"]
                )
        for panel, groups in pairs.items():
            if len(groups) != {"blind": 8, "diagnostic": 12}[panel] or any(
                set(gs) != {"single", "unfinished", "complete"}
                for gs in groups.values()
            ):
                raise ValueError("Missing paired branches")
            m[panel + "_all_three"] = sum(all(gs.values()) for gs in groups.values())
        aggregate[arm] = dict(m)
    result = dict(
        previous_sha256=hashlib.sha256(surgical_path.read_bytes()).hexdigest(),
        audit=load(DEST / "audit.json"),
        training=load(DEST / "training.json"),
        readout_sha256=hashlib.sha256((HERE / "paired.npz").read_bytes()).hexdigest(),
        fit_log=(OUT / "paired-fit.log").read_text()
        if (OUT / "paired-fit.log").exists()
        else None,
        metrics=aggregate,
        grades=grades,
        live=live_results(original, DEST),
        rows=rows,
    )
    (HERE / "transfer-evidence.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(aggregate, indent=2))


if __name__ == "__main__":
    main()
