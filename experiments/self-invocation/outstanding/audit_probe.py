"""Check whether switching off the fitted Action row helps the name probe."""

import json

import experiment as e
from trial_outstanding import OUT, PARENT, READINESS, report_name, sample, save


def main():
    archive = json.loads((READINESS / "evidence.json").read_text())
    if e.fingerprint(PARENT) != archive["checkpoints"]["parent_sha256"]:
        raise ValueError("Parent checksum mismatch")
    probes = json.loads((OUT / "probe.json").read_text())
    if len(probes) != 80:
        raise ValueError("Incomplete name probe")
    result = []
    with e.serve(PARENT, context=4096):
        for i, r in enumerate(probes, 1):
            start = sample(r["input"])
            reused = start == r["start"]
            answer = r["answer"] if reused else report_name(r["input"], start)
            result.append(dict(key=r["key"], start=start, reused=reused, answer=answer))
            save(OUT / "parent.json", result)
            if i % 20 == 0:
                print("Parent probe", i, "of", len(probes), flush=True)


if __name__ == "__main__":
    main()
