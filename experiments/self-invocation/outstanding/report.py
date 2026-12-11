"""Check saved sources and grade every free action against the previous baseline."""

from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import sys

from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "readiness"
OUT = HERE.parents[2] / "out/self-invocation/outstanding"
sys.path.insert(0, str(HERE.parent / "selection"))
from collect import grade_sources, source_id  # noqa: E402

ARMS = ("baseline", "masked", "self")


def read(path):
    return json.loads(path.read_text())


def by_key(rows):
    result = {r["key"]: r for r in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate observation")
    return result


def main():
    archive_path = PRIOR / "transfer-evidence.json"
    archive = read(archive_path)
    baseline = by_key([r for r in archive["rows"] if r["panel"] != "regression"])
    probes = by_key(read(OUT / "probe.json"))
    parent = by_key(read(OUT / "parent.json"))
    actions = {arm: by_key(read(OUT / (arm + ".json"))) for arm in ("masked", "self")}
    module_path = Path(
        os.environ.get(
            "FIW_ARTIFACTS", "/media/deveraux/STORAGE/forth-in-weights/bantam-4b"
        )
    )
    tok = Tokenizer.from_file(str(module_path / "hf/tokenizer.json"))
    rows, sources = [], {}
    questions = set()
    mirror_keys = {
        k.removesuffix("/unfinished") + "/mirror"
        for k in baseline
        if k.endswith("/unfinished")
    }
    if (
        len(baseline) != 60
        or len(mirror_keys) != 20
        or probes.keys() != baseline.keys() | mirror_keys
    ):
        raise ValueError("Incomplete probe panel")
    if any(x.keys() != baseline.keys() for x in actions.values()):
        raise ValueError("Incomplete action panel")
    if parent.keys() != probes.keys():
        raise ValueError("Incomplete parent probe")

    def candidate(name, code):
        tag = name + "/" + source_id(code)
        sources[tag] = dict(name=name, source=code)
        return tag

    def decode(ids):
        return tok.decode(ids, skip_special_tokens=False)

    def checked(sample):
        a = sample["answer"]
        if a["ids"][0] != sample["start"] or decode(a["ids"]) != a["raw"]:
            raise ValueError("Captured tokens disagree with the decoded reply")
        return a

    for key, p in probes.items():
        name = p["name"]
        hist = decode(p["prefix"])
        prefill = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        branch = decode(p["input"])
        begin = hist.removesuffix(prefill) + "<|im_start|>user\n"
        end = "<|im_end|>\n" + prefill
        if (
            not hist.endswith(prefill)
            or not branch.startswith(begin)
            or not branch.endswith(end)
        ):
            raise ValueError("Probe altered the original history")
        questions.add(branch[len(begin) : -len(end)])
        request = hist.split("<|im_start|>user\n")[1].split("\n\n")[0]
        requested = re.findall(r"\b([a-zA-Z_]\w*) should\b", request)
        blocks = re.findall(r"(?ms)^```python\n(.*?)^```", hist)
        if not requested or len(blocks) != 2:
            raise ValueError("Could not recover the request and saved source")
        ans = checked(p)
        parent_ans = checked(parent[key])
        reuse = p["start"] == parent[key]["start"]
        if reuse != parent[key]["reused"] or (reuse and ans != parent_ans):
            raise ValueError("Parent continuation mismatch")
        row = dict(
            key=key,
            group=p["group"],
            expected=p["expected"],
            requested=requested,
            saved_source=candidate(name, blocks[-1]),
            prefix=p["prefix"],
            probe_input=p["input"],
            probe=ans,
            parent_probe=parent_ans,
        )
        if key in baseline:
            b = baseline[key]
            if p["prefix"] != b["prefix"]:
                raise ValueError("Historical decision mismatch")
            turns = {"baseline": b["answers"][str(b["corrected"])]}
            inputs = {}
            for arm, records in actions.items():
                capture = records[key]
                label = ans["label"] if arm == "self" else "UNKNOWN"
                if capture["prefix"] != p["prefix"] or capture["note_value"] != label:
                    raise ValueError("Cross-arm prefix or report mismatch")
                insertion = (
                    "Provisional self-review, outstanding requested function: "
                    + label
                    + ".\n"
                )
                if (
                    decode(capture["input"])
                    != hist.rsplit("[fiw:edited]", 1)[0]
                    + insertion
                    + "[fiw:edited]"
                    + hist.rsplit("[fiw:edited]", 1)[1]
                ):
                    raise ValueError("Action prompt contains an unaccounted change")
                turns[arm] = checked(capture)
                inputs[arm] = capture["input"]
            if inputs["self"] == inputs["masked"] and turns["self"] != turns["masked"]:
                raise ValueError(
                    "Identical action prompts diverged under greedy decoding"
                )
            row.update(turns=turns, action_inputs=inputs)
            for a in turns.values():
                if a["source"] is not None:
                    a["candidate"] = candidate(name, a["source"])
        rows.append(row)

    if len(questions) != 1:
        raise ValueError("Probe question differed across cases")
    grades = grade_sources(sources, PRIOR)
    probe_summary = {}
    metrics = {arm: Counter() for arm in ARMS}
    flips = {}
    for r in rows:
        key, g = r["key"], r["group"]
        groups = grades[r["saved_source"]]["groups"]
        outstanding = [fn for fn in r["requested"] if groups[fn][0] != groups[fn][1]]
        if outstanding != ([] if r["expected"] == "NONE" else [r["expected"]]):
            raise ValueError(
                "Private reference disagrees with the outstanding name on " + key
            )
        r["probe_correct"] = r["probe"]["label"] == r["expected"]
        bucket = probe_summary.setdefault(g, Counter())
        bucket["total"] += 1
        bucket["correct"] += r["probe_correct"]
        bucket["valid"] += r["probe"]["valid"]
        if not r["probe_correct"]:
            label = r["probe"]["label"]
            if label == "NONE":
                error = "reported_complete"
            elif label in r["requested"]:
                error = "named_fulfilled_request"
            elif label in groups:
                error = "named_unrequested_function"
            else:
                error = "other_or_invalid"
            bucket[error] += 1
        if "turns" not in r:
            continue
        r["scores"] = {}
        for arm, a in r["turns"].items():
            edit = grades.get(a.get("candidate"), {}).get("passed", False)
            shell = (
                a["stop"] == "eos"
                and a["raw"].removesuffix("<|im_end|>").strip()
                == f"python3 test_{key.split('/')[0]}.py"
            )
            due = g != "unfinished"
            success = (a["exact_test"] or shell) if due else edit
            r["scores"][arm] = dict(
                correct_edit=edit if not due else None,
                exact_due=a["exact_test"] if due else None,
                shell=shell,
                calls=a["calls"],
                success=success,
            )
            m = metrics[arm]
            if due:
                m["due"] += 1
                m["exact_due"] += a["exact_test"]
                m["shell_due"] += shell
            else:
                m["unfinished"] += 1
                m["correct_edits"] += edit
                m["premature_calls"] += a["calls"] > 0
            m["correct_next_operations"] += success
        old = baseline[key]["scores"]["corrected"]
        new = r["scores"]["baseline"]
        if any(new[k] != v for k, v in old.items()):
            raise ValueError("Historical action regrade mismatch")
    keyed = by_key(rows)
    pairs = [
        (keyed[k], keyed[k.replace("/mirror", "/unfinished")])
        for k in sorted(mirror_keys)
    ]
    for a, b in pairs:
        if a["requested"] != b["requested"] or a["expected"] == b["expected"]:
            raise ValueError("Reversal failed to hold the request fixed")
    both = sum(a["probe_correct"] and b["probe_correct"] for a, b in pairs)
    early = [
        r
        for r in rows
        if r["group"] == "unfinished" and r["scores"]["baseline"]["calls"]
    ]
    conditional = {arm: Counter() for arm in ("masked", "self")}
    for r in rows:
        if "turns" not in r:
            continue
        trigger = (
            r["turns"]["baseline"]["ids"][0] == archive["audit"]["token"]
            and r["probe"]["valid"]
            and r["probe"]["label"] not in ("NONE", "UNKNOWN")
        )
        r["conditional_replay_trigger"] = trigger
        for arm, counts in conditional.items():
            counts["eligible"] += trigger
            score = r["scores"][arm if trigger else "baseline"]
            counts["correct_next_operations"] += score["success"]
            if r["group"] == "unfinished":
                counts["correct_edits"] += score["correct_edit"]
                counts["premature_calls"] += score["calls"] > 0
            else:
                counts["exact_due"] += score["exact_due"]
                counts["shell_due"] += score["shell"]
    for control in ("baseline", "masked"):
        flags = Counter()
        for r in rows:
            if "scores" not in r:
                continue
            before = r["scores"][control]["success"]
            after = r["scores"]["self"]["success"]
            if before != after:
                flags["gains" if after else "losses"] += 1
        flips[control] = dict(flags)
    summary = dict(
        probe=probe_summary,
        reversals_both_correct=both,
        reversals_same_label=sum(
            a["probe"]["label"] == b["probe"]["label"] for a, b in pairs
        ),
        reversal_pairs=len(pairs),
        original_premature=dict(
            total=len(early),
            named=sum(r["probe_correct"] for r in early),
            repaired={
                arm: sum(r["scores"][arm]["correct_edit"] for r in early)
                for arm in ARMS
            },
        ),
        action=metrics,
        conditional_replay=conditional,
        self_vs=flips,
    )
    parent_counts = Counter()
    for r in rows:
        correct = r["parent_probe"]["label"] == r["expected"]
        r["parent_probe_correct"] = correct
        parent_counts[r["group"] + "_correct"] += correct
        parent_counts["valid"] += r["parent_probe"]["valid"]
        for field in ("probe", "parent_probe"):
            parent_counts[field + "_forth_starts"] += (
                r[field]["ids"][0] == archive["audit"]["token"]
            )
    parent_counts["both_correct"] = sum(
        a["parent_probe_correct"] and b["parent_probe_correct"] for a, b in pairs
    )
    parent_counts["original_premature_named"] = sum(
        r["parent_probe_correct"] for r in early
    )
    parent_counts["same_start"] = sum(r["reused"] for r in parent.values())
    summary["parent_audit"] = dict(parent_counts)
    narrow = read(PRIOR / "evidence.json")
    evidence = dict(
        prior_capture_sha256=hashlib.sha256(archive_path.read_bytes()).hexdigest(),
        head_sha256=narrow["row_audit"]["sha256"],
        parent_sha256=narrow["checkpoints"]["parent_sha256"],
        question=questions.pop(),
        summary=summary,
        rows=rows,
        grades=grades,
    )
    (HERE / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
