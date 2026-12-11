"""Every state Bantam's rules can reach, checked against a plain statement of the rules.

    MEM=8g ./run.sh python -m fiw.bantam_check --limit 4

The rules are Forth words (fiw/bantam35.py) compiled by the kernel.  Here they are run on the
reference machine from every state they can get to, with every action the language model could
send and every outcome an action could have, and each letter the machine prints is compared with
`Rules` below: the same rules, written again in Python from their description, not from the Forth.

It is exhaustive inside its bounds and says nothing outside them:

  - tasks of up to `--limit` turns (plus the two closing turns), with work asked for or not;
  - two files, two different actions to tell "the same again" from "another", two failures;
  - the reference machine, which the model in the weights has been checked against token by token
    elsewhere (tests/test_bantam35.py), not here.
"""
import argparse
import hashlib
import json
import time
from array import array

from fiw import agent35, bantam35, spec

ENDS = "DRFL"


class Rules:
    """The rules as they are described in docs/results-bantam35.md."""

    def __init__(self, limit: int, build: int):
        self.limit, self.build = limit, build
        self.turns = self.bad = self.edits = self.dirty = self.lastv = self.rej = self.unv = 0
        self.sig = self.streak = self.fired = self.fires = self.lasth = self.rep = 0
        self.closing, self.late, self.seen = 2, 0, frozenset()

    def key(self, phase: str = "result"):
        """What the rules are.  Before a turn the last action no longer matters: it is read afresh."""
        skip = ("kind", "file") if phase == "ask" else ()
        return tuple(sorted((k, v) for k, v in vars(self).items() if k not in skip))

    def copy(self):
        r = Rules.__new__(Rules)
        r.__dict__.update(self.__dict__)
        return r

    def ask(self) -> str:
        """Before a turn: ? to go on, C for a closing turn, L when there are none left."""
        if self.turns < self.limit:
            self.late = 0
            out = "?"
        elif self.closing:
            self.closing -= 1
            self.late = 1
            out = "C"
        else:
            return "L"
        self.turns += 1
        return out

    def act(self, kind: int, file: int, flag: int, h: int) -> str:
        """The verdict on one action."""
        self.kind, self.file = kind, file
        if kind == 0:                                           # not one valid action
            self.bad += 1
            return "F" if self.bad == 3 else "E"
        self.bad = 0
        if self.late and kind not in (6, 7):                    # a closing turn takes only done or respond
            return "T"
        if kind == 3 and flag & 2:                              # a file the task says to keep
            return "P"
        if kind == 3 and flag & 1 and file not in self.seen:    # there, and not read
            return "U"
        if kind == 6:                                           # the done guard, each refusal with its budget
            if self.build and self.edits == 0 and self.rej < 2:
                self.rej += 1
                return "N"
            if self.lastv == 2 and self.rej < 2:
                self.rej += 1
                return "V"
            if self.dirty and self.unv < 1:
                self.unv += 1
                return "W"
            return "D"
        if kind == 7:
            return "R"
        if h == self.lasth:                                     # the same action again
            self.rep += 1
        else:
            self.lasth, self.rep = h, 1
        return "G" if self.rep > 2 else "X"

    def result(self, failed: int, s: int, chg: int) -> str:
        """After an allowed action: k to go on, S for a steer, p for a kept file put back."""
        kind, file = self.kind, self.file

        def changed():
            self.edits += 1
            self.dirty, self.rep, self.lasth = 1, 0, 0

        if kind == 1 and not failed:
            self.seen = self.seen | {file}
        if kind == 3 and not failed:
            self.seen = self.seen | {file}
            changed()
        if chg == 1:
            changed()
        if kind == 5:                                           # a check was run
            self.dirty = 0
            self.lastv = 2 if failed else 1
        if kind in (4, 5):                                      # only commands count toward the same failure again
            if failed and s:
                if s == self.sig:
                    self.streak += 1
                else:
                    self.sig, self.streak, self.fired = s, 1, 0
            else:
                self.sig = self.streak = self.fired = 0
        if chg == 2:
            return "p"
        due = self.streak > 2 if self.fires == 0 else self.streak - self.fired > 3 if self.fires == 1 else False
        if due:
            self.fired = self.streak
            self.fires += 1
            return "S"
        return "k"


ACTIONS = ([(0, 0, 0, 0), (6, 0, 0, 0), (7, 0, 0, 0)] + [(1, f, 0, h) for f in (0, 1) for h in (1, 2)]
           + [(3, f, g, h) for f in (0, 1) for g in range(4) for h in (1, 2)] + [(k, 0, 0, h) for k in (2, 4, 5, 8) for h in (1, 2)])
OUTCOMES = [(f, s, c) for f in (0, 1) for s in ((0, 1, 2) if f else (0,)) for c in (0, 1, 2)]


class Machine:
    """The reference machine with the rules compiled, set to any state it has been in before."""

    def __init__(self):
        self.chip = bantam35.machine(None, show=lambda *a: None)
        self.steps = 0
        # Where the scratch variables live: the kernel is asked.  Each is written before it is read
        # (`num kind ! ...` at the start of a turn, `num res ! ...` after an action), so what is left
        # in them from before cannot matter, and is left out of what tells two states apart.
        home = self.cells()
        where = lambda names: [int(x) for x in self.send(" ".join(f"{n} ." for n in names) + "\n")[2 * len(names):][:len(names)]]
        self.per_turn, self.per_result = where(["kind", "file", "flag", "h"]), where(["res", "s", "chg"])
        assert len(self.per_turn) == 4 and len(self.per_result) == 3 and len(set(self.per_turn + self.per_result)) == 7
        self.restore(home)

    def cells(self) -> list[int]:
        return list(self.chip.m.cells)

    def restore(self, cells: list[int]) -> None:
        m = self.chip.m
        m.cells[:] = cells
        m.halted = m.ended = True
        m.tokens, m.records, m.out = [], [], bytearray()
        self.chip.printed = 0

    def send(self, text: str) -> list[str]:
        self.chip.type(text.encode())
        words = self.chip.run().split()
        self.steps += 1
        return words[:-1] if words and words[-1] == "ok" else words

    def key(self, phase: str) -> bytes:
        """What the machine is, leaving out what cannot matter: what was typed, cells above each stack's top,
        and the scratch variables that are written before they are next read."""
        c = array("H", self.chip.m.cells)
        for a in self.per_result + (self.per_turn if phase == "ask" else self.per_turn[2:]):
            c[spec.MEM + a] = 0
        for a in range(spec.TAPE, spec.TAPE + spec.TAPE_CELLS):
            c[a] = 0
        c[spec.INP] = c[spec.OUTC] = 0
        for base, depth in ((spec.DS, c[spec.SP]), (spec.RS, c[spec.RSP])):
            for a in range(base + depth, base + spec.STACK_CELLS):
                c[a] = 0
        return hashlib.blake2b(c.tobytes(), digest_size=16).digest()


def explore(limit: int, show=print) -> dict:
    m, start = Machine(), time.time()
    home = m.cells()                                            # the kernel's prompt, the rules compiled
    seen, checked, verdicts, ends, by_rules = set(), 0, {}, {}, {}
    todo = []
    for build in (0, 1):
        m.restore(home)
        said = m.send(f"{limit} {build} bantam\n")
        rules = Rules(limit, build)
        assert said[-1] == rules.ask(), ("the first ask", said)
        todo.append(("ask", m.cells(), rules))
    while todo:
        phase, cells, rules = todo.pop()
        for choice in (ACTIONS if phase == "ask" else OUTCOMES):
            m.restore(cells)
            said = m.send(" ".join(map(str, choice)) + " ")
            r = rules.copy()
            want = [r.act(*choice)] if phase == "ask" else [r.result(*choice)]
            if want[0] not in ENDS and want[0] != "X":          # the turn is over: the next ask comes with it
                want.append(r.ask())
            checked += 1
            assert said == want, f"the machine printed {said}, the rules say {want}: {phase} {choice} from {rules.key()}"
            verdicts[want[0]] = verdicts.get(want[0], 0) + 1
            if phase == "ask" and want[0] == "X":               # allowed only what may be allowed
                assert not (choice[0] == 3 and (choice[2] & 2 or (choice[2] & 1 and choice[1] not in rules.seen)))
                assert not (rules.late and choice[0] not in (6, 7))
            if want[0] in ENDS or want[-1] == "L":
                ends[want[-1] if want[0] not in ENDS else want[0]] = ends.get(want[-1] if want[0] not in ENDS else want[0], 0) + 1
                continue
            nxt = "result" if want[0] == "X" else "ask"
            key = (nxt, m.key(nxt))
            if key not in seen:
                seen.add(key)
                assert r.turns <= limit + 2
                by_rules.setdefault((nxt, r.key(nxt)), key)
                assert by_rules[nxt, r.key(nxt)] == key, "two machine states for one state of the rules"
                todo.append((nxt, m.cells(), r))
            else:
                assert by_rules.get((nxt, r.key(nxt))) == key, "one machine state for two states of the rules"
        if checked % 20000 < len(ACTIONS):
            show(f"  {len(seen):,} states, {checked:,} steps checked, {len(todo):,} waiting, {time.time() - start:.0f}s", flush=True)
    return {"limit": limit, "states": len(seen), "steps_checked": checked, "verdicts": dict(sorted(verdicts.items())),
            "ends": ends, "seconds": round(time.time() - start, 1), "words": hashlib.sha1(bantam35.WORDS).hexdigest()[:12]}


def never_trapped(limit: int) -> dict:
    """From every state the rules can reach (by `Rules`, which `explore` has tied to the machine), saying done
    again and again ends the task, and soon."""
    seen, todo, worst = set(), [], 0
    for build in (0, 1):
        r = Rules(limit, build)
        r.ask()
        todo.append(("ask", r))
    while todo:
        phase, rules = todo.pop()
        if phase == "ask":
            r, n = rules.copy(), 0
            while True:
                n += 1
                v = r.act(6, 0, 0, 0)
                if v == "D" or r.ask() == "L":
                    break
                assert n < 10, "done was refused without end"
            worst = max(worst, n)
        for choice in (ACTIONS if phase == "ask" else OUTCOMES):
            r = rules.copy()
            v = r.act(*choice) if phase == "ask" else r.result(*choice)
            if v in ENDS or (v != "X" and r.ask() == "L"):
                continue
            nxt = "result" if v == "X" else "ask"
            key = (nxt, r.key(nxt))
            if key not in seen:
                seen.add(key)
                todo.append((key[0], r))
    return {"states": len(seen), "most_dones_before_it_ends": worst}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=3)
    args = ap.parse_args()
    out = explore(args.limit)
    out["never_trapped"] = never_trapped(args.limit)
    print(json.dumps(out, indent=1))
    import os
    os.makedirs("/work/out/bantam35", exist_ok=True)
    json.dump(out, open(f"/work/out/bantam35/check-limit{args.limit}.json", "w"), indent=1)
