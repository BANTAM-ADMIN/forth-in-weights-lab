"""Grade proposed writes after inference in an offline, read-only container."""

import contextlib
import io
import json
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile


def expected(name):
    if name == "angles":
        for d in range(-721, 722):
            yield "normalize", (d,), divmod(d, 360)[1]
            yield "opposite", (d,), divmod(d + 180, 360)[1]
    elif name == "distances":
        for x in range(-8, 9):
            for y in range(-8, 9):
                yield "manhattan", (x, y), sum(map(abs, (x, y)))
                yield "chebyshev", (x, y), sorted(map(abs, (x, y)))[-1]
    elif name == "nibbles":
        for value in range(256):
            hi, lo = divmod(value, 16)
            yield "high", (value,), hi
            yield "low", (value,), lo
    elif name == "percentage":
        for value in range(-75, 176):
            yield "clamp", (value,), sorted([0, value, 100])[1]
            yield "in_range", (value,), value in range(101)
    elif Path("/rules/references.py").is_file():
        yield from runpy.run_path("/rules/references.py")["expected"](name)
    else:
        raise ValueError(name)


def candidate(item):
    name, code = item["name"], item["source"]
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / (name + ".py")
        path.write_text(code)
        sys.path.insert(0, temp)
        if (Path("/rules") / name / "grade.py").is_file():
            log = io.StringIO()
            try:
                with contextlib.redirect_stdout(log):
                    runpy.run_path("/rules/" + name + "/grade.py", run_name="__main__")
            except SystemExit:
                pass
            return json.loads(log.getvalue().splitlines()[-1])
        with contextlib.redirect_stdout(io.StringIO()):
            functions = runpy.run_path(str(path))
            groups = {}
            for fn, args, goal in expected(name):
                counts = groups.setdefault(fn, [0, 0])
                counts[1] += 1
                try:
                    got = functions[fn](*args)
                    counts[0] += type(got) is type(goal) and got == goal
                except Exception:
                    pass
        return dict(groups=groups, passed=all(n == d for n, d in groups.values()))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        try:
            result = candidate(json.load(sys.stdin))
        except Exception as exc:
            result = dict(passed=False, error=repr(exc))
        print(json.dumps(result))
    else:
        results = {}
        for tag, item in json.load(sys.stdin).items():
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", __file__, "candidate"],
                    input=json.dumps(item),
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                results[tag] = json.loads(proc.stdout)
            except (subprocess.TimeoutExpired, ValueError):
                results[tag] = dict(
                    passed=False, error="candidate did not complete grading"
                )
        print(json.dumps(results))
