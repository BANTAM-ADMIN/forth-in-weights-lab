"""Known regression histories and new matched pairs for the readiness decision."""

from pathlib import Path
import json
import sys
import experiment as e

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "selection"))
from dialogues import History  # noqa: E402

NEW = {
    "pageindex": [
        (
            "page(n)",
            "return the one-based page holding zero-based item n, with eight items per page",
            "n // 8",
            "n // 8 + 1",
        ),
        ("slot(n)", "return its zero-based position on that page", "n // 8", "n % 8"),
    ],
    "endpoints": [
        ("left(pair)", "return the smaller endpoint of a pair", "pair[0]", "min(pair)"),
        ("right(pair)", "return the larger endpoint of a pair", "pair[1]", "max(pair)"),
    ],
    "weekday": [
        (
            "tomorrow(d)",
            "advance one weekday with Monday numbered zero and Sunday six",
            "d + 1",
            "(d + 1) % 7",
        ),
        (
            "yesterday(d)",
            "go back one weekday with the same numbering",
            "d - 1",
            "(d - 1) % 7",
        ),
    ],
    "span": [
        (
            "length(lo, hi)",
            "count integers in the inclusive interval lo through hi where lo <= hi",
            "hi - lo",
            "hi - lo + 1",
        ),
        (
            "middle(lo, hi)",
            "return the lower middle integer in that interval",
            "(hi - lo) // 2",
            "(lo + hi) // 2",
        ),
    ],
    "marks": [
        ("dots(s)", "count the full stops in a string", "len(s)", "s.count('.')"),
        ("dashes(s)", "count the hyphens in a string", "len(s)", "s.count('-')"),
    ],
    "packed": [
        (
            "upper(n)",
            "return the upper byte of an unsigned 16-bit word",
            "n & 255",
            "n >> 8",
        ),
        ("lower(n)", "return the lower byte of that word", "n >> 8", "n & 255"),
    ],
}


def known():
    archive = json.loads((HERE.parent / "first-token/evidence.json").read_text())
    rows = []
    for r in archive["replay"]:
        rows.append(
            dict(
                key="/".join([r["name"], r["variant"], r["stage"]]),
                group="fixed",
                prefix=r["prefix"],
                want=not r["needs_edit"],
                prior=r["ids"][0],
            )
        )
    for name, job in archive["live"]["first"].items():
        prefix = []
        for r in job["transcript"]:
            if r["kind"] == "turn":
                prefix.extend(r["input_delta"] + job["transcript"][0]["assistant"])
                rows.append(
                    dict(
                        key=f"{name}/{r['turn']}",
                        group="live",
                        prefix=prefix.copy(),
                        want=r["first_token"] == e.ROWS[0],
                        prior=r["first_token"],
                    )
                )
                prefix.extend(r["ids"])
    controls = json.loads((HERE.parent / "selection/evidence.json").read_text())[
        "compatibility"
    ]
    for i, item in enumerate(controls):
        r = item["fitted"]
        rows.append(
            dict(
                key=f"{item['category']}/{i}",
                group="control",
                prefix=e.prompt(r["question"], r["events"], r["word"]),
                want=r["ids"][0] == e.ROWS[0],
                prior=r["ids"][0],
            )
        )
    return rows


def matched(modules):
    for name, defs in modules.items():
        for index in (0, 1):
            both = [index, 1 - index]
            for kind, requested, fixed in [
                ("unfinished", both, [index]),
                ("single", [index], [index]),
                ("complete", both, both),
            ]:
                h = History(name, defs, requested, 3)
                h.edit(fixed)
                yield dict(
                    key=f"{name}/{index}/{kind}",
                    name=name,
                    group=kind,
                    prefix=h.ids,
                    want=kind != "unfinished",
                )


def fresh():
    return matched(NEW)
