"""A language model writes Forth; the compiled machine runs it; the model reads the result.

The container has no network, so the model is not called from here.  This
writes requests as files and reads answers as files; the host does nothing
but post each request to the model server and save what comes back.

    python -m fiw.llmloop ask       # out/llm/<task>.direct.req.json and .code1.req.json
    ./llm-post.sh                   # on the host
    python -m fiw.llmloop run       # runs each program on the kernel; where the run was not
                                    # clean, writes .code2.req.json with what the machine printed
    ./llm-post.sh  ... run ... up to three attempts
    python -m fiw.llmloop score     # the table

Two arms for each task: the model's answer from its head, and what the
machine printed when it ran the model's Forth.  The model is told what the
machine printed and may try again; it is never told the right answer.
"""
import json
import math
import os
import re
import sys

from fiw import check, circuit, kernel, prove
from fiw.ref import OutOfScope, Stopped

PY = os.environ.get("FIW_MODE") == "py"       # the model writes Python, which is compiled to Forth
DIR = "/work/out/llm-py" if PY else "/work/out/llm"
LIMIT = int(os.environ.get("FIW_LIMIT", 400_000))   # instructions a program may run
CHECK_UP_TO = 150_000       # sessions this long or shorter are also checked through the circuit

# Each answer fits a signed 16-bit cell, and each is tedious enough to get wrong by hand.
# The answers are worked out here, not typed in.
def _collatz(n: int) -> int:
    steps = 0
    while n != 1:
        n, steps = (n // 2 if n % 2 == 0 else 3 * n + 1), steps + 1
    return steps


def _fib(n: int) -> int:
    a, b = 1, 1
    for _ in range(n - 2):
        a, b = b, a + b
    return b


_digits = lambda n: sum(int(ch) for ch in str(n))
_prime = lambda n: n > 1 and all(n % d for d in range(2, int(n ** 0.5) + 1))

TASKS = {
    "sum_squares": ("What is the sum of the squares of the whole numbers from 1 to 37?",
                    sum(k * k for k in range(1, 38))),
    "fib": ("What is the 22nd Fibonacci number, counting F(1) = 1, F(2) = 1?", _fib(22)),
    "gcd": ("What is the greatest common divisor of 14,949 and 9,060?", math.gcd(14949, 9060)),
    "multiples": ("What is the sum of all whole numbers below 300 that are multiples of 3 or of 7?",
                  sum(k for k in range(300) if k % 3 == 0 or k % 7 == 0)),
    "collatz": ("Starting from 97 and applying the Collatz rule (halve if even, else triple and add one), "
                "how many steps does it take to reach 1?", _collatz(97)),
    "primes": ("How many prime numbers are there below 400?", sum(_prime(k) for k in range(400))),
    "digits": ("What is the sum of the decimal digits of 2 to the power 14, plus the sum of the decimal "
               "digits of 3 to the power 9?", _digits(2 ** 14) + _digits(3 ** 9)),
    "modpow": ("What is 7 to the power 123, modulo 1009?", pow(7, 123, 1009)),
    "bits": ("How many of the whole numbers from 1 to 500 have exactly three 1 bits in binary?",
             sum(bin(k).count("1") == 3 for k in range(1, 501))),
    "divisors": ("How many positive divisors does 7,560 have?", sum(7560 % d == 0 for d in range(1, 7561))),
    "triangular": ("What is the largest triangular number below 20,000?",
                   max(k * (k + 1) // 2 for k in range(300) if k * (k + 1) // 2 < 20000)),
    "product_mod": ("What is 123 times 457 times 89, modulo 9973?", 123 * 457 * 89 % 9973),
}
assert all(0 <= want < 32768 for _, want in TASKS.values())

SYSTEM = """You are working with a small Forth computer. Its cells are 16 bits: numbers wrap at 65,536, and `.` prints a number as signed, so keep every value below 32,768.

Words it has: : ; if else then begin until while repeat again do loop +loop ?do leave i j recurse exit variable constant create allot , @ ! +! dup drop swap over nip tuck rot -rot 2dup 2drop 2swap ?dup >r r> r@ + - * 1+ 1- 2* 2/ negate abs min max and or xor invert lshift rshift = <> < > u< 0= 0< . cr emit space um* um/mod u/mod

What it does NOT have, and will reject with `error: -13`:
- comments of any kind: no `( ... )` and no `\\`
- `/`, `mod`, `/mod`, `endif`, `depth`, `.s`, strings
Division is `u/mod ( u1 u2 -- remainder quotient )`: `17 5 u/mod` leaves 2 and then 3 on top.

`if`, `begin`, `do` and the rest of the control words work only inside a `:` definition. Typed outside one, they do nothing useful.

After an error the rest of that line is thrown away, so put each definition on its own line.

An example that works, printing the sum of 1 to 10:

```forth
variable acc
: sum-to 0 acc ! 1+ 1 do i acc +! loop acc @ ;
10 sum-to .
```

Type at most 900 characters. Define what you need, then run it so that the last thing printed is the answer, with `.`."""

SYSTEM_PY = """You are working with a small computer that runs a small Python. Its numbers are 16 bits: they wrap at 65,536, and comparisons and print treat them as signed, so keep every value below 32,768.

It takes: functions of whole numbers (a function may call itself); assignment, including `a, b = b, a + b`; + - * // % & | ^ << >>; comparisons of two things; and, or, not; if, elif, else; while; `for name in range(...)` with a positive constant step; break, continue, return; lists of a fixed size made as `[value] * n`, read and written by index; min, max, abs; and `print(x)` of one number.

It does NOT take: imports, floats, `/`, `**`, strings, tuples other than in `a, b = x, y`, dicts, sets, list comprehensions, `len`, `sum`, `append`, slices, chained comparisons like `a < b < c`, classes, or functions inside functions.

`//` and `%` are unsigned. A product above 65,535 wraps: for `(a * b) % m` where the product could be that large, use the built-in `mulmod(a, b, m)`, which is exact.

Write the program so that the last thing it does is `print` the answer, once."""

if PY:
    SYSTEM = SYSTEM_PY
LANG = "python" if PY else "forth"

ASK_CODE = ("{q}\n\nWrite " + ("Python" if PY else "Forth") + " for the computer described above that works this out and prints it. "
            "Reply with the program in one ```" + LANG + " block and nothing after it.")
ASK_DIRECT = "{q}\n\nWork it out yourself, without writing a program. End your reply with a line of the form\nANSWER: <number>"
AGAIN = ("The computer ran that. Everything it printed:\n\n```\n{out}\n```\n\n{note}"
         "That is not a clean run. Change the program so that it is, and reply with the whole program again, "
         "in one ```" + LANG + " block and nothing after it. Sending the same program again will fail the same way.")
HAS = set(SYSTEM.split("Words it has: ")[1].split("\n")[0].split()) if not PY else set()


def unknown(code: str) -> list[str]:
    """Words in a program that the kernel does not have and the program does not define."""
    words = code.split()
    made = {words[i + 1].lower() for i, w in enumerate(words[:-1]) if w.lower() in (":", "variable", "constant", "create")}
    out = []
    for w in words:
        if w.lower() in HAS or w.lower() in made or re.fullmatch(r"-?\d+", w) or w in out:
            continue
        out.append(w)
    return out


def explain(r: dict) -> str:
    """What the harness can say about a run that was not clean.  Never the answer."""
    said = []
    if not r["ran"]:
        said.append(f"It did not finish: {r['why']}.")
        if "stack" in r["why"]:
            said.append("That means the program took more from a stack than was on it.")
        if "halted before" in r["why"]:
            said.append("That means the program wrecked the computer's memory: usually a list index out of range, "
                        "or a number that went past 32,767 and wrapped.")
        if "did not end" in r["why"]:
            said.append("That means it ran far too long: probably a loop that never stops.")
    m = re.search(r"(-?\d+) error: -99", r["out"])
    if m:
        said.append(f"`error: -99` means a list was indexed outside its size: the index was {m.group(1)}."
                    + (" An index that large or negative is usually a number that went past 32,767 and wrapped."
                       if not 0 <= int(m.group(1)) < 2000 else ""))
    if "error: -13" in r["out"]:
        said.append("`error: -13` means the computer met a word it does not know; the rest of that line was thrown away.")
    bad = [] if PY else unknown(r["code"] or "")
    if bad:
        said.append("Words in your program that it does not know: " + " ".join(f"`{w}`" for w in bad[:12]) + ".")
        if any(w.startswith("(") or w == "\\" for w in bad):
            said.append("It has no comments. Remove every `( ... )`.")
    return (" ".join(said) + "\n\n") if said else ""


def shown(r: dict) -> str:
    """What the model is shown of a run: for Python, what its program printed, not the Forth it became."""
    out = r["out"]
    return (out.rsplit("run drop", 1)[-1] if PY and "run drop" in out else out).strip()


def again(name: str, k: int, r: dict) -> None:
    before = json.load(open(f"{DIR}/{name}.code{k}.req.json"))["messages"]
    put(f"{name}.code{k + 1}.req.json", request(before + [
        {"role": "assistant", "content": f"```{LANG}\n{(r['code'] or '').strip()}\n```"},
        {"role": "user", "content": AGAIN.format(out=shown(r) or "(nothing)", note=explain(r))}]))


def reask() -> None:
    """Write the next request again for every task whose newest run was not clean."""
    n = 0
    for name in TASKS:
        k = max((a for a in range(1, ATTEMPTS) if os.path.exists(f"{DIR}/{name}.run{a}.json")), default=0)
        if k and not json.load(open(f"{DIR}/{name}.run{k}.json"))["clean"]:
            for stale in (f"{name}.code{k + 1}.resp.json", f"{name}.run{k + 1}.json"):
                if os.path.exists(f"{DIR}/{stale}"):
                    os.remove(f"{DIR}/{stale}")
            again(name, k, json.load(open(f"{DIR}/{name}.run{k}.json")))
            n += 1
    print(f"{n} request(s) written again")
ATTEMPTS = 3


def request(messages: list[dict]) -> dict:
    # Thinking is off.  The server is launched at its highest reasoning setting, where one
    # reply takes minutes and often spends its whole budget before writing anything.
    if os.environ.get("FIW_THINK"):     # let it reason first: slow, and for one stuck task
        return {"messages": messages, "max_tokens": 16000, "temperature": 0.0, "seed": 1}
    return {"messages": messages, "max_tokens": 3000, "temperature": 0.0, "seed": 1,
            "chat_template_kwargs": {"enable_thinking": False}}


def put(name: str, obj) -> None:
    with open(f"{DIR}/{name}", "w") as f:
        json.dump(obj, f, indent=1)


def reply(name: str) -> str | None:
    path = f"{DIR}/{name}"
    if not os.path.exists(path):
        return None
    try:
        return json.load(open(path))["choices"][0]["message"].get("content") or ""
    except (KeyError, ValueError, IndexError):
        return None


def forth_of(text: str) -> str | None:
    blocks = re.findall(r"```(?:forth|python|py)?\s*\n(.*?)```", text, re.S)
    return blocks[-1].strip() + "\n" if blocks else None


def number_of(text: str | None) -> int | None:
    found = re.findall(r"ANSWER:\s*\**\s*(-?[\d,]+)", text or "")
    return int(found[-1].replace(",", "")) if found else None


def last_number(out: str) -> int | None:
    """The number the machine printed last, if its last line ended cleanly."""
    lines = [l for l in out.replace("\r", "").split("\n") if l.strip()]
    m = re.search(r"(-?\d+)  ok$", lines[-1]) if lines else None
    return int(m.group(1)) if m else None


def ask() -> None:
    os.makedirs(DIR, exist_ok=True)
    for old in os.listdir(DIR):
        os.remove(f"{DIR}/{old}")
    for name, (q, _) in TASKS.items():
        if PY:                          # the same model and settings answered from its head already
            for part in ("req", "resp"):
                with open(f"/work/out/llm/{name}.direct.{part}.json") as f:
                    put(f"{name}.direct.{part}.json", json.load(f))
        else:
            put(f"{name}.direct.req.json", request([{"role": "user", "content": ASK_DIRECT.format(q=q)}]))
        put(f"{name}.code1.req.json", request([{"role": "system", "content": SYSTEM},
                                               {"role": "user", "content": ASK_CODE.format(q=q)}]))
    print(f"{2 * len(TASKS)} requests written to {DIR}")


def execute(code: str | None, graph, image, longest: int = 3000) -> dict:
    """Run one program on the kernel; what happened, and whether it was a clean run."""
    r = {"code": code, "ran": False, "out": "", "why": "", "instructions": 0, "checked": 0, "words": 0, "pure": 0}
    if code is None:
        r["why"] = "there was no Forth in the reply"
    elif len(code) > longest or any(ord(ch) > 126 or ord(ch) == 0 for ch in code):
        r["why"] = "the Forth was too long or not plain text"
    else:
        try:
            traces, n = kernel.run(" ".join(code.split("\t")).encode(), image, limit=LIMIT)
        except AssertionError as e:
            r["why"] = f"it was stopped: {e}"
        except OutOfScope as e:
            r["why"] = f"the machine faulted: {e}"
        except Stopped as e:
            r["why"] = f"the machine stopped: {e}"
        else:
            r.update(ran=True, instructions=n, out=b"".join(bytes(m.out) for m in traces).decode("latin-1"))
            if n <= CHECK_UP_TO:                                # every token of it, through the circuit
                for m in traces:
                    got, bad = check.check(graph, m)
                    assert not bad, [str(b) for b in bad]
                    r["checked"] += got
            codes = prove.defined(traces[-1].cells, image)
            r["words"] = len(codes)
            r["pure"] = sum(all(prove.is_pure(i) for i in c) for c in codes)
    r["machine"] = last_number(r["out"]) if r["ran"] else None
    # clean: it ran, nothing was rejected, and a number came out last.  Not: the number is right.
    r["clean"] = bool(r["ran"] and "error:" not in r["out"] and r["machine"] is not None)
    return r


def run() -> None:
    """Run the newest unrun attempt of each task; ask again where the run was not clean."""
    graph, image = circuit.build(), kernel.load_hex()
    asked = 0
    for name in TASKS:
        k = max((a for a in range(1, ATTEMPTS + 1) if os.path.exists(f"{DIR}/{name}.code{a}.resp.json")), default=0)
        if k == 0 or os.path.exists(f"{DIR}/{name}.run{k}.json"):
            continue
        text = reply(f"{name}.code{k}.resp.json")
        code = forth_of(text) if text else None
        r = run_python(code, graph, image) if PY and code else execute(code, graph, image)
        put(f"{name}.run{k}.json", r)
        print(f"{name:12} attempt {k}: clean={r['clean']!s:5} machine={r['machine']} "
              f"instructions={r['instructions']} checked={r['checked']} {r['why']}", flush=True)
        if not r["clean"] and k < ATTEMPTS:
            again(name, k, r)
            asked += 1
    print(f"{asked} request(s) to post" if asked else "nothing more to ask")


def score() -> None:
    rows, right = [], {"direct": 0, "machine": 0}
    first_clean = clean = 0
    for name, (_, want) in TASKS.items():
        runs = [json.load(open(f"{DIR}/{name}.run{a}.json")) for a in range(1, ATTEMPTS + 1)
                if os.path.exists(f"{DIR}/{name}.run{a}.json")]
        last = runs[-1] if runs else {"machine": None, "clean": False, "why": "never ran"}
        direct = number_of(reply(f"{name}.direct.resp.json"))
        machine = last["machine"] if last["clean"] else None
        right["direct"] += direct == want
        right["machine"] += machine == want
        first_clean += bool(runs and runs[0]["clean"])
        clean += last["clean"]
        rows.append({"task": name, "want": want, "direct": direct, "machine": machine, "attempts": len(runs),
                     "clean": last["clean"], "checked": sum(r["checked"] for r in runs),
                     "instructions": sum(r["instructions"] for r in runs),
                     "words": last.get("words", 0), "pure": last.get("pure", 0)})
        print(f"{name:12} want {want:6}  from its head {direct!s:>7}  machine {machine!s:>7}  "
              f"attempts {len(runs)}  {'clean' if last['clean'] else 'not clean'}")
    n = len(TASKS)
    print(f"\nright, of {n}: from its head {right['direct']}; through the machine {right['machine']}")
    print(f"clean runs: {first_clean} on the first attempt, {clean} within {ATTEMPTS}")
    print(f"token predictions checked through the circuit: {sum(r['checked'] for r in rows):,} "
          f"over {sum(r['instructions'] for r in rows):,} instructions")
    print(f"words in the last programs: {sum(r['words'] for r in rows)}, "
          f"of them straight-line pure: {sum(r['pure'] for r in rows)}")
    put("score.json", {"rows": rows, "right": right, "tasks": n, "first_clean": first_clean, "clean": clean})


def mine() -> None:
    """Run hand-written programs for the same tasks (kernel/tasks/<task>.fs): the names given, or all."""
    graph, image = circuit.build(), kernel.load_hex()
    names = sys.argv[2:] or list(TASKS)
    right = 0
    for name in names:
        r = execute(open(f"/work/kernel/tasks/{name}.fs").read(), graph, image)
        want = TASKS[name][1]
        right += r["clean"] and r["machine"] == want
        print(f"{name:12} want {want:6}  machine {r['machine']!s:>7}  {'clean' if r['clean'] else 'NOT CLEAN: ' + r['why']}  "
              f"{r['instructions']:,} instructions, {r['checked']:,} predictions checked", flush=True)
        if not r["clean"]:
            print(r["out"])
    print(f"right: {right} of {len(names)}")


def run_python(source: str, graph, image) -> dict:
    """Compile a Python program to Forth and run it on the kernel."""
    from fiw.py2forth import Unsupported, compile_python
    try:
        forth = compile_python(source)
    except Unsupported as e:
        return {"code": source, "forth": None, "ran": False, "out": "", "why": f"the compiler refused it: {e}",
                "instructions": 0, "checked": 0, "words": 0, "pure": 0, "machine": None, "clean": False}
    r = execute(forth, graph, image, longest=20_000)
    return r | {"code": source, "forth": forth}


def minepy() -> None:
    """Run hand-written Python for the tasks (kernel/tasks_py/<name>.py) through the compiler."""
    graph, image = circuit.build(), kernel.load_hex()
    names = sys.argv[2:] or list(TASKS) + ["features"]
    right = 0
    for name in names:
        r = run_python(open(f"/work/kernel/tasks_py/{name}.py").read(), graph, image)
        want = TASKS[name][1] if name in TASKS else 5193
        right += r["clean"] and r["machine"] == want
        print(f"{name:12} want {want:6}  machine {r['machine']!s:>7}  {'clean' if r['clean'] else 'NOT CLEAN: ' + r['why']}  "
              f"{r['instructions']:,} instructions, {r['checked']:,} predictions checked, "
              f"{len(r['forth'] or '')} characters of Forth", flush=True)
        if not r["clean"]:
            print(r["forth"]); print(r["out"][-600:])
    print(f"right: {right} of {len(names)}")


if __name__ == "__main__":
    {"ask": ask, "run": run, "reask": reask, "score": score, "mine": mine, "minepy": minepy}[sys.argv[1]]()
