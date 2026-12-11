"""A small Bantam: an agent harness whose rules run on the Forth machine inside a Qwen3.5 model.

    ./bantam.sh                                   # talk to it
    LM=<Qwen3.5-4B> MEM=28g ./run.sh --gpu python -m fiw.bantam35 --task all

Bantam Factory (the user's own harness, in JavaScript) gives a model typed actions and
checks each one.  This is a cut-down core of it for Qwen3.5-4B, with the same split as
fiw/agent35.py: the rules in Forth on the machine in the weights, the text on the host.

The rules, each after Bantam's (src/agent.js, done-guard.js, bug-stall.js, terminal-closure.js):

  - **Turns.** A limit, then two closing turns in which only done or respond is taken.
  - **Form.** A reply that is not one valid action is sent back; three in a row ends the task.
  - **Read before you change.** An edit to a file that is there and has not been read is refused.
  - **The done guard.** done is refused when nothing was changed and the task asked for work;
    when the last check failed; and once when code was changed and nothing has been run since.
    Each refusal has a budget, so a wrong one can never trap the run.
  - **The same failure again.** The same failure from three commands in a row brings a steer to
    isolate it, and once more four failures later.  Only commands count: Bantam starts the count again
    at any turn with no failure in it, so a change between two failing runs would hide the stall.
  - **Going in circles.** The same action a third time in a row, with nothing changed between, is refused.
  - **Kept files.** A file the task says must not be changed is not changed: an edit is refused, and a
    command that changes it has its change undone.

One more action than Bantam has: `forth`, a line of Forth for the kernel on the machine in the weights.
That is the language model using the computer inside it.

The host turns each reply into three numbers (what kind of action, which file, a flag) and,
after running it, three more (did it fail, a number for the failure, did files change).  The
Forth words keep every count and make every decision.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time

from fiw import agent35, forth35, spec

WORDS = b"""variable turns variable lim variable closing variable late variable bad variable edits variable dirty
variable lastv variable rej variable unv variable sig variable streak variable fired variable fires variable build
variable kind variable file variable flag variable res variable s variable chg
variable h variable lasth variable rep
create seen 64 cells allot
: say emit cr ;
: num 0 begin key dup 32 > while 48 - swap 10 * + repeat drop ;
: seen? cells seen + @ ;
: see 1 swap cells seen + ! ;
: clear 64 0 do 0 i cells seen + ! loop ;
: reset 0 turns ! 0 bad ! 0 edits ! 0 dirty ! 0 lastv ! 0 rej ! 0 unv ! 0 sig ! 0 streak ! 0 fired ! 0 fires !
 0 late ! 2 closing ! 0 lasth ! 0 rep ! clear ;
: empty? build @ edits @ 0= and rej @ 2 < and ;
: failed? lastv @ 2 = rej @ 2 < and ;
: unver? dirty @ unv @ 1 < and ;
: guard empty? if 1 rej +! 78 exit then failed? if 1 rej +! 86 exit then unver? if 1 unv +! 87 exit then 68 ;
: invalid 1 bad +! bad @ 3 = if 70 else 69 then ;
: unread? kind @ 3 = flag @ 1 and and file @ seen? 0= and ;
: kept? kind @ 3 = flag @ 2 and and ;
: circles h @ lasth @ = if 1 rep +! else h @ lasth ! 1 rep ! then rep @ 2 > ;
: closes kind @ 6 = kind @ 7 = or ;
: gate kind @ 0= if invalid exit then 0 bad !
 late @ closes 0= and if 84 exit then
 kept? if 80 exit then
 unread? if 85 exit then
 kind @ 6 = if guard exit then
 kind @ 7 = if 82 exit then
 circles if 71 exit then 88 ;
: bump dup sig @ = if drop 1 streak +! else sig ! 1 streak ! 0 fired ! then ;
: calm 0 streak ! 0 sig ! 0 fired ! ;
: ran? kind @ 3 > kind @ 6 < and ;
: track ran? if res @ if s @ dup if bump else drop calm then else calm then then ;
: changed 1 edits +! 1 dirty ! 0 rep ! 0 lasth ! ;
: mark kind @ 1 = res @ 0= and if file @ see then
 kind @ 3 = res @ 0= and if file @ see changed then
 chg @ 1 = if changed then
 kind @ 5 = if 0 dirty ! res @ if 2 lastv ! else 1 lastv ! then then ;
: due fires @ 0= if streak @ 2 > exit then fires @ 1 = if streak @ fired @ - 3 > exit then 0 ;
: after num res ! num s ! num chg ! mark track chg @ 2 = if 112 say exit then
 due if streak @ fired ! 1 fires +! 83 else 107 then say ;
: turn? turns @ lim @ < if 0 late ! 63 exit then closing @ if closing @ 1 - closing ! 1 late ! 67 exit then 76 ;
: ends dup 68 = over 82 = or swap 70 = or ;
: bantam build ! lim ! reset begin turn? dup 76 = if say exit then say 1 turns +!
 num kind ! num file ! num flag ! num h ! gate dup say
 dup 88 = if drop after else ends if exit then then again ;
"""
KINDS = {"read_file": 1, "search": 2, "write_file": 3, "replace": 3, "shell": 4, "done": 6, "respond": 7, "forth": 8, "calc": 8}
FIELDS = {"read_file": ["p"], "search": ["q"], "write_file": ["p", "content"], "replace": ["p", "old", "new"],
          "shell": ["c"], "done": ["summary"], "respond": ["text"], "forth": ["code"], "calc": ["expr"]}
SYSTEM = """You are Bantam, a coding agent working in a project directory. Reply with exactly ONE JSON action and nothing else.

Actions:
{"a":"read_file","p":"path"}
{"a":"write_file","p":"path","content":"the whole text of the file"}
{"a":"replace","p":"path","old":"exact text now in the file","new":"what replaces it"}
{"a":"search","q":"a regular expression to look for in the files"}
{"a":"shell","c":"one shell command"}
{"a":"calc","expr":"whole-number arithmetic, like (17 * 23 - 5) // 2"}
{"a":"forth","code":"one line of Forth"}
{"a":"done","summary":"what you changed and how you checked it"}
{"a":"respond","text":"an answer for the user"}

Rules:
- Read a file before you change it.
- After changing code, run it or its tests before done.
- done means checked and working. Use respond only for a question that needs no work.
- calc and forth both run on the small computer inside you, which is exact. calc takes ordinary arithmetic with
  + - * // % and brackets, and works for values from -32768 to 32767. forth takes a line of Forth.
- For any arithmetic, use calc. Do not work numbers out yourself."""
SAYS = {
    "E": "That was not one valid action. Reply with exactly one JSON object in one of the listed forms, and nothing else.",
    "cut": "Your reply was cut off before the action was finished: it was too long. Write a shorter file, "
           "or write the file in two or three parts (the first with write_file, the rest appended with shell).",
    "P": "Refused: the task says {p} must not be changed. Find a way that leaves it as it is, or respond to say it cannot be done.",
    "G": "Refused: that is the same action three times in a row, and it will give the same result. Do something different.",
    "p": "A file the task says must not be changed was changed by that command. It has been put back as it was.",
    "U": "Refused: you have not read {p}. Read it first, then change it.",
    "N": "Refused: you called done, and this run has not changed a single file. A plan is not a deliverable. "
         "Name the file the task needs changed, and change it now.",
    "V": "Refused: you called done, but the last check you ran did not come back clean. Fix what it reported, "
         "run it again, and call done when it comes back clean.",
    "W": "Refused: you changed code and have run nothing since, so the change has never been run. "
         "Run it or its tests now, then call done.",
    "T": "The turn limit is reached. Reply now with done (if the work is finished and checked) or respond (to say where it stands).",
    "S": "You have hit the same failure three times. Running the whole thing again will not find it. Isolate it: "
         "write a tiny separate check of just the failing part on small inputs you can work out by hand, fix it there, then put it back.",
}
ENDS = {"D": "done", "R": "answered", "F": "three replies in the wrong form", "L": "turn limit"}
BUILD = re.compile(r"\b(fix|add|implement|write|create|make|build|change|update|refactor|rename|remove|delete|repair|convert|port)\b", re.I)
KEEP = re.compile(r"(?:without\s+(?:changing|modifying|touching|editing)|(?:do\s+not|don't|never|must\s+not)\s+(?:change|modify|touch|edit))\s+([\w./-]+\.\w+)", re.I)
RUNS = re.compile(r"\b(pytest|unittest|python3?|node|npm|make|bash|sh|go|cargo|\./\S+)\b")
TASKS = {
    "sum": ({"inventory.py": "def total(prices):\n    s = 0\n    for p in prices[1:]:\n        s += p\n    return s\n",
             "test_inventory.py": "from inventory import total\n\ndef test_total():\n    assert total([1, 2, 3]) == 6\n\nif __name__ == '__main__':\n    test_total()\n    print('ok')\n"},
            "total() in inventory.py gives the wrong sum. Fix it. There is a test in test_inventory.py.",
            "from inventory import total; assert total([1, 2, 3]) == 6 and total([5]) == 5"),
    "slug": ({"text.py": "def shout(text):\n    return text.upper()\n"},
             "Add a function slugify(text) to text.py. It lowercases the text and turns each space into a hyphen.",
             "from text import slugify, shout; assert slugify('Hello Big World') == 'hello-big-world' and shout('a') == 'A'"),
    "stock": ({"stock.py": "LIMIT = 5\n\ndef low_stock(items):\n    return [name for name, units in items.items() if units < LIMIT]\n",
               "report.py": "from stock import low_stock\n\ndef report(items):\n    return ', '.join(low_stock(items)) or 'nothing low'\n"},
              "report() should list items with fewer than 10 units. Right now it lists those with fewer than 5. Fix it.",
              "from report import report; assert report({'a': 7, 'b': 12, 'c': 9}) == 'a, c' and report({'z': 50}) == 'nothing low'"),
    "what": ({"stock.py": "LIMIT = 5\n\ndef low_stock(items):\n    return [name for name, units in items.items() if units < LIMIT]\n"},
             "What does low_stock in stock.py do? Just tell me.", None),
}


def first_action(text: str) -> str | None:
    """The first whole {...} in the text, minding strings; None if none has closed yet.

    Bantam holds the model to one action with a grammar.  Here the reply is ended at its first action."""
    start = text.find("{")
    if start < 0:
        return None
    depth, quoted, skip = 0, False, False
    for k in range(start, len(text)):
        ch = text[k]
        if skip:
            skip = False
        elif quoted:
            skip, quoted = ch == "\\", ch != '"'
        elif ch == '"':
            quoted = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:k + 1]
    return None


def parse(reply: str) -> dict | None:
    """One valid action, or None."""
    start, end = reply.find("{"), reply.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        a = json.loads(reply[start:end + 1], strict=False)
    except ValueError:
        return None
    if not isinstance(a, dict) or a.get("a") not in FIELDS:
        return None
    if any(not isinstance(a.get(k), str) or (k != "new" and k != "content" and not a[k].strip()) for k in FIELDS[a["a"]]):
        return None
    return a


def inside_of(where: str, path: str) -> str | None:
    full = os.path.realpath(os.path.join(where, path))
    return full if full.startswith(os.path.realpath(where) + os.sep) else None


def state_of(where: str) -> dict:
    out = {}
    for root, _, names in os.walk(where):
        for n in names:
            p = os.path.join(root, n)
            try:
                out[p] = hashlib.sha1(open(p, "rb").read()).hexdigest()
            except OSError:
                pass
    return out


def carry_out(a: dict, where: str) -> tuple[str, bool, int]:
    """Do the action.  Returns what was seen, whether it failed, and a number for the failure (0: none)."""
    kind = a["a"]
    if kind in ("read_file", "write_file", "replace"):
        full = inside_of(where, a["p"])
        if full is None:
            return "That path is outside the project directory.", True, 0
    if kind == "read_file":
        if not os.path.isfile(full):
            return f"No such file: {a['p']}", True, 0
        text = open(full, errors="replace").read()
        return text if len(text) < 6000 else text[:6000] + "\n... (cut)", False, 0
    if kind == "write_file":
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w") as f:
            f.write(a["content"])
        return f"Wrote {a['p']} ({len(a['content'])} characters).", False, 0
    if kind == "replace":
        if not os.path.isfile(full):
            return f"No such file: {a['p']}", True, 0
        text = open(full).read()
        if text.count(a["old"]) != 1:
            return f"Not changed: the old text is in {a['p']} {text.count(a['old'])} times. It must be there exactly once.", True, 0
        with open(full, "w") as f:
            f.write(text.replace(a["old"], a["new"]))
        return f"Changed {a['p']}.", False, 0
    command = f"grep -rnE --include='*' -- {json.dumps(a['q'])} . | head -40" if kind == "search" else a["c"]
    seen = agent35.shell(command, where)
    failed = kind == "shell" and "<returncode>0</returncode>" not in seen
    lines = [l.strip() for l in seen.splitlines() if l.strip() and not l.startswith("<")]
    mark = re.sub(r"0x[0-9a-f]+|\d+\.\d+s", "", lines[-1]) if failed and lines else ""
    return seen, failed, (int(hashlib.sha1(mark.encode()).hexdigest(), 16) % 30000 + 1) if mark else 0


def to_forth(expr: str) -> tuple[str | None, str]:
    """Ordinary whole-number arithmetic as a line of Forth for the kernel, or None and why not.

    The model writes a notation it knows; this does the stack bookkeeping.  The cells are 16 bits, so a
    value outside them is refused here: the kernel would wrap it and print something wrong without a sign of it."""
    import ast
    words = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.FloorDiv: "u/mod nip", ast.Mod: "u/mod drop"}
    acts = {ast.Add: lambda x, y: x + y, ast.Sub: lambda x, y: x - y, ast.Mult: lambda x, y: x * y,
            ast.FloorDiv: lambda x, y: x // y, ast.Mod: lambda x, y: x % y}

    def go(n):
        if isinstance(n, ast.Constant) and type(n.value) is int:
            code, value = str(n.value), n.value
        elif isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            code, value = go(n.operand)
            code, value = code + " negate", -value
        elif isinstance(n, ast.BinOp) and type(n.op) in words:
            (left, x), (right, y) = go(n.left), go(n.right)
            if type(n.op) in (ast.FloorDiv, ast.Mod) and (x < 0 or y <= 0):
                raise ValueError("// and % need a value of 0 or more divided by one above 0")
            code, value = f"{left} {right} {words[type(n.op)]}", acts[type(n.op)](x, y)
        else:
            raise ValueError("only whole numbers, + - * // % and brackets")
        if not -32768 <= value <= 32767:
            raise ValueError("a value in it is outside the computer's range, -32768 to 32767")
        return code, value

    try:
        code = go(ast.parse(expr.strip().replace("^", "**"), mode="eval").body)[0] + " ."
    except (ValueError, SyntaxError, ZeroDivisionError, RecursionError) as e:
        return None, f"calc cannot take that: {e if isinstance(e, ValueError) else 'it is not whole-number arithmetic'}."
    return (code, "") if len(code) <= 120 else (None, "calc cannot take that: it is too long for one line. Do it in parts.")


class Inside:
    """The computer the language model can use: a second kernel on the same machine in the weights."""

    def __init__(self, model):
        self.model, self.chip = model, None

    def run(self, code: str) -> tuple[str, bool]:
        from fiw.ref import Stopped
        if not 0 < len(code) <= 120 or "\n" in code:
            return "One line of Forth, up to 120 characters.", True
        if self.chip is None:
            self.chip = agent35.Chip(self.model)
            self.chip.run()
        try:
            self.chip.type(code.encode("latin-1", "replace") + b"\n")
            out = self.chip.run(limit=300_000).strip()
        except (Stopped, AssertionError) as e:                 # below the stack, outside memory, or no end
            self.chip = None                                    # that kernel is lost; the next line gets a new one
            return f"The machine stopped ({str(e) or 'it did not finish'}). It has been started again, with nothing defined.", True
        said = out[len(code):].strip() if out.startswith(code) else out
        said = said[:-2].strip() if said.endswith("ok") else said     # the kernel's own prompt
        return said or "(nothing printed)", "error" in said


def work(chip, model, messages: list[dict], where: str, task: str, limit: int = 12, show=print, inside=None) -> dict:
    """One task: type `limit build bantam` at the kernel and serve its loop until it ends."""
    kept = {os.path.normpath(p) for p in KEEP.findall(task)}
    at, t0 = (chip.checked, chip.seconds), time.time()
    files: dict[str, int] = {}
    def heard() -> list[str]:
        """What the machine printed until it wanted a key: a verdict, then (unless it ended) what it asks next."""
        words = chip.run().split()
        return words[:-1] if words and words[-1] == "ok" else words

    chip.type(f"{limit} {int(bool(BUILD.search(task)))} bantam\n".encode())
    asked = heard()[-1]                                         # after the kernel's echo of the line
    turns, log, ended, summary = 0, [], None, ""
    while ended is None:
        if asked == "L":
            ended = ENDS["L"]
            break
        turns += 1
        if asked == "C":
            messages.append({"role": "user", "content": SAYS["T"]})
            show("[machine] the turn limit is reached: a closing turn")
        reply = model.reply(messages)
        reply = first_action(reply) or reply                    # one action a turn: nothing after it is kept
        messages.append({"role": "assistant", "content": reply})
        a = parse(reply)
        show(f"\n[qwen, turn {turns}] {reply if len(reply) < 900 else reply[:900] + ' ...'}")
        cut = a is None and getattr(model, "cut", False)       # the reply ran out of room before the action closed
        kind = KINDS[a["a"]] if a else 0
        if a and a["a"] == "shell" and RUNS.search(a["c"]):
            kind = 5                                            # it runs something: a check
        path = a.get("p", "") if a else ""
        number = files.setdefault(path, len(files) % 64) if path else 0
        full = inside_of(where, path) if path else None
        there = int(full is not None and os.path.exists(full)) + 2 * int(bool(path) and os.path.normpath(path) in kept)
        same = int(hashlib.sha1(json.dumps(a, sort_keys=True).encode()).hexdigest(), 16) % 30000 + 1 if a else 0
        chip.type(f"{kind} {number} {there} {same} ".encode())
        said = heard()
        verdict = said[0]
        log.append(verdict)
        if verdict == "X":
            before = state_of(where) if kind in (4, 5) else None
            saved = {p: open(os.path.join(where, p), "rb").read() for p in kept if os.path.isfile(os.path.join(where, p))} if before else {}
            if kind == 8:
                code, why = to_forth(a["expr"]) if a["a"] == "calc" else (a["code"], "")
                seen, failed = (inside or Inside(None)).run(code) if code else (why, True)
                mark = 0
            else:
                seen, failed, mark = carry_out(a, where)
            changed = int(before is not None and state_of(where) != before)
            for p, was in saved.items():                        # a command changed a file that must be kept: put it back
                full = os.path.join(where, p)
                if not os.path.isfile(full) or open(full, "rb").read() != was:
                    with open(full, "wb") as f:
                        f.write(was)
                    changed = 2
            who = "[the computer inside]" if kind == 8 else "[host]"
            show(f"[machine] allowed -> {who} {a['a']} {path or a.get('c', a.get('q', a.get('code', a.get('expr', ''))))[:120]}\n{seen if len(seen) < 1500 else seen[:1500] + ' ...'}")
            chip.type(f"{int(failed)} {mark} {changed} ".encode())
            said = heard()
            steer, back = said[0] == "S", said[0] == "p"
            log[-1] += said[0] if steer or back else ""
            if steer:
                show("[machine] the same failure three times: steer")
            if back:
                show("[machine] a kept file was changed by that command: put back")
            messages.append({"role": "user", "content": seen + ("\n\n" + SAYS["S"] if steer else "") + ("\n\n" + SAYS["p"] if back else "")})
            asked = said[1]
        elif verdict in ENDS:
            ended = ENDS[verdict]
            summary = (a or {}).get("summary") or (a or {}).get("text") or ""
        else:
            note = SAYS["cut" if verdict == "E" and cut else verdict].format(p=path)
            show(f"[machine] refused ({verdict}): {note}")
            messages.append({"role": "user", "content": note})
            asked = said[1]
    show(f"\n[machine] stopped: {ended}." + (f"\n[bantam] {summary}" if summary else "")
         + f"\n[machine] its rules took {chip.checked - at[0]:,} tokens in {chip.seconds - at[1]:.1f}s, every one the model's own; "
           f"the whole task {time.time() - t0:.0f}s")
    return {"ended": ended, "turns": turns, "verdicts": "".join(log), "machine_tokens": chip.checked - at[0]}


def machine(model, show=print):
    """The machine with Bantam's words compiled.  The kernel compiles them once, in the model, every token
    checked; the cells are then kept, and later starts boot from them."""
    name = f"/work/out/bantam35/cells-{hashlib.sha1(WORDS).hexdigest()[:12]}.json"
    if os.path.exists(name):
        chip = agent35.Chip(model, cells=json.load(open(name)))
        show(f"the machine, as the kernel left it after compiling Bantam's words: boot record of {chip.fed:,} tokens")
        return chip
    chip = agent35.Chip(model)
    chip.run()
    for line in WORDS.splitlines(keepends=True):                # a line at a time, as the kernel takes them
        chip.type(line)
        out = chip.run()
        assert "error" not in out, out
    show(f"Bantam's words typed at the kernel and compiled by it: {chip.checked:,} tokens"
         + (", every one the model's own" if model is not None else " (reference machine only)") + f", {chip.seconds:.0f}s")
    if model is not None:
        os.makedirs(os.path.dirname(name), exist_ok=True)
        json.dump(chip.m.cells, open(name, "w"))
    return chip


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", help="one of: " + ", ".join(TASKS) + ", all")
    ap.add_argument("--chat", action="store_true")
    ap.add_argument("--limit", type=int, default=12, help="turns a task")
    ap.add_argument("--edit", help="a low-rank change to Qwen's weights (a LoRA file), folded in before use")
    ap.add_argument("--ask", help="a file of questions, one a line, each asked as its own task")
    args = ap.parse_args()
    import transformers
    transformers.logging.set_verbosity_error()
    t = time.time()
    built = forth35.as_model(forth35.build()).cuda()
    print(f"the machine: {type(built).__name__}, {built.config.num_hidden_layers} layers, bfloat16; built in {time.time() - t:.0f}s", flush=True)
    chip = machine(built)
    computer = Inside(built)
    qwen = agent35.Qwen(edit=args.edit)
    qwen.enough = first_action                                  # stop writing once one action is whole
    qwen.limit = 3000                                           # a whole file can be one action
    print("Qwen3.5-4B loaded", flush=True)
    if args.ask:
        tally = {}
        for line in [l.strip() for l in open(args.ask) if l.strip()]:
            where = agent35.scratch({}, "bantam-ask")
            log = []
            r = work(chip, qwen, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": line}], where, line, 6,
                     show=log.append, inside=computer)
            used = any("[the computer inside]" in x for x in log)
            said = next((x.split("[bantam] ", 1)[1].split("\n")[0] for x in reversed(log) if "[bantam] " in x), "")
            tally[line] = (used, r["ended"], r["turns"], said)
            print(f"{'forth' if used else '     '} | {r['ended']:9s} | {r['turns']} | {line} -> {said[:110]}", flush=True)
        print(f"\nused the computer inside on {sum(t[0] for t in tally.values())} of {len(tally)}")
    elif args.chat:
        where = agent35.scratch({}, "bantam")
        messages = [{"role": "system", "content": SYSTEM}]
        print(f"\nReady.  Type a task or a question; quit ends.  The project directory is {where}, in this container.")
        while True:
            print("\nyou> ", end="", flush=True)
            line = sys.stdin.readline()
            if not line or line.strip() == "quit":
                break
            if line.strip():
                messages.append({"role": "user", "content": line.strip()})
                work(chip, qwen, messages, where, line, args.limit, inside=computer)
    else:
        results = {}
        for name in (TASKS if args.task == "all" else [args.task]):
            files, task, check = TASKS[name]
            where = agent35.scratch(files, "bantam-" + name)
            print(f"\n===== {name}: {task}")
            r = work(chip, qwen, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task}], where, task, args.limit, inside=computer)
            if check:
                hidden = subprocess.run([sys.executable, "-c", check], cwd=where, capture_output=True, text=True)
                r["solved"] = hidden.returncode == 0
                print(f"[check the agent never sees] {'passed' if r['solved'] else 'failed: ' + hidden.stderr.strip()[-200:]}")
            results[name] = r
        print("\n", json.dumps(results, indent=1), f"\nmachine tokens checked: {chip.checked:,}, none wrong; machine {chip.seconds:.0f}s, Qwen {qwen.seconds:.0f}s")
