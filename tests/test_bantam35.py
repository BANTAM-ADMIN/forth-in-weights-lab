"""The small Bantam's rules, in Forth on the machine, with the language model's replies scripted.

Quick, on the reference machine alone:      MEM=8g ./run.sh python -m pytest tests/test_bantam35.py -s
With the model checking every token (GPU):  BANTAM_MODEL=1 MEM=24g ./run.sh --gpu python -m pytest tests/test_bantam35.py -s
"""
import json
import os

from fiw import agent35, bantam35, forth35

J = json.dumps
READ, TEST = J({"a": "read_file", "p": "inventory.py"}), J({"a": "shell", "c": "python test_inventory.py"})
FIX = J({"a": "replace", "p": "inventory.py", "old": "prices[1:]", "new": "prices"})
BREAK = J({"a": "replace", "p": "inventory.py", "old": "s += p", "new": "s += q"})
LOOK, DONE, SAY = J({"a": "shell", "c": "ls"}), J({"a": "done", "summary": "fixed"}), J({"a": "respond", "text": "It sums."})


class Scripted:
    seconds = 0.0

    def __init__(self, replies):
        self.replies = list(replies)

    def reply(self, messages):
        return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]


def test_a_reply_ends_at_its_first_action():
    one = J({"a": "write_file", "p": "a.py", "content": 'print("{}")\n# } \\" {'})
    assert bantam35.first_action(one + "\n" + DONE) == one and bantam35.parse(bantam35.first_action(one + DONE))["p"] == "a.py"
    assert bantam35.first_action(one[:-3]) is None and bantam35.first_action("no action") is None
    assert bantam35.first_action("Sure: " + SAY + " ok?") == SAY


def test_ordinary_arithmetic_becomes_forth():
    f = bantam35.to_forth
    assert f("3*3600 + 25*60") == ("3 3600 * 25 60 * + .", "") and f("(17 * 23 - 5) // 2")[0] == "17 23 * 5 - 2 u/mod nip ."
    assert f("-7 + 100 % 9")[0] == "7 negate 100 9 u/mod drop + ."
    for bad in ("211 * 997", "2 ** 3", "1.5 + 2", "os.system('x')", "7 // 0", "(-7) // 2", "what"):
        assert f(bad)[0] is None and f(bad)[1].startswith("calc cannot take that"), bad
    computer = bantam35.Inside(None)                            # and the kernel gives what Python gives
    for e in ("3*3600 + 25*60", "(17 * 23 - 5) // 2", "-7 + 100 % 9", "144 * 37 + 9", "4096 - 1777", "100 - 250"):
        assert computer.run(f(e)[0]) == (str(eval(e)), False), e


def test_every_rule():
    model = forth35.as_model(forth35.build()).cuda() if os.environ.get("BANTAM_MODEL") else None
    chip = bantam35.machine(model)
    files = bantam35.TASKS["sum"][0]
    seen_by_model, computer = [], bantam35.Inside(model)

    def go(replies, task="Fix total() in inventory.py.", limit=12):
        where = agent35.scratch(files, "bantam-test")
        seen_by_model.clear()
        r = bantam35.work(chip, Scripted(replies), seen_by_model, where, task, limit, show=lambda *a: None, inside=computer)
        return r["ended"], r["verdicts"]

    assert go([READ, FIX, TEST, DONE]) == ("done", "XXXD")                       # read, change, check, done
    assert go([FIX, READ, FIX, TEST, DONE]) == ("done", "UXXXD")                 # no change before reading
    assert go([DONE, DONE, DONE]) == ("done", "NND")                             # nothing changed: refused twice, then let go
    assert go([READ, FIX, DONE, TEST, DONE]) == ("done", "XXWXD")                # changed and never run: refused once
    assert go([READ, FIX, DONE, DONE]) == ("done", "XXWD")                       # ... and only once
    assert go([READ, BREAK, TEST, DONE, DONE, DONE]) == ("done", "XXXVVD")       # the last check failed: refused twice
    assert go([READ, TEST, FIX, TEST, DONE]) == ("done", "XXXXD")                # a failing check, then fixed and clean
    assert go(["not json"]) == ("three replies in the wrong form", "EEF")
    assert go(["not json", "nope", LOOK, "bad", "bad", LOOK, SAY]) == ("answered", "EEXEEXR")   # a good reply starts the count again
    bad = lambda tag: J({"a": "write_file", "p": "inventory.py", "content": f"def total(prices):\n    return q  # {tag}\n"})
    stuck = [READ] + [x for k in range(7) for x in (bad(k), TEST)] + [DONE]      # seven tries, the same failure each time
    assert go(stuck, limit=30) == ("done", "X" * 7 + "S" + "X" * 8 + "S" + "VVD")  # a steer at the third, and again four later
    assert go([LOOK, READ, LOOK], limit=3) == ("turn limit", "XXXTT")            # the limit, then two closing turns
    assert go([LOOK, READ, LOOK, DONE], task="What is in here?", limit=3) == ("done", "XXXD")   # done in a closing turn; no work asked
    assert go([SAY], task="What does total do?") == ("answered", "R")
    assert go([LOOK, LOOK, LOOK, LOOK, READ, LOOK, SAY]) == ("answered", "XXGGXXR")       # the same action a third time: refused
    assert go([READ, TEST, FIX, TEST, TEST, TEST, DONE]) == ("done", "XXXXXGD")          # a change between starts the count again
    keep = "Make the test pass without changing inventory.py."
    assert go([READ, FIX, SAY], task=keep) == ("answered", "XPR")                        # a kept file: the edit is refused
    sed = J({"a": "shell", "c": "sed -i s/1:// inventory.py"})
    assert go([sed, SAY], task=keep) == ("answered", "XpR")                              # ... and a command's change is undone
    assert "prices[1:]" in open("/tmp/agent35/bantam-test/inventory.py").read()
    calc = J({"a": "forth", "code": "37 144 * 9 + ."})
    assert go([calc, SAY], task="What is 37 times 144 plus 9? Use forth.") == ("answered", "XR")
    assert seen_by_model[-2]["content"] == "5337"                                         # what the computer inside printed
    assert go([J({"a": "forth", "code": "drop drop drop"}), calc, SAY], task="Try it.")[1] == "XXR"
    plain = J({"a": "calc", "expr": "3*3600 + 25*60"})
    assert go([plain, SAY], task="How many seconds are in 3 hours and 25 minutes?") == ("answered", "XR")
    assert seen_by_model[-2]["content"] == "12300"
    assert go([J({"a": "calc", "expr": "211 * 997"}), SAY], task="x")[1] == "XR" and "range" in seen_by_model[-2]["content"]   # below the stack: started again
    print(f"{chip.checked:,} machine tokens" + (", every one the model's own" if model is not None else " (reference machine only)"))
