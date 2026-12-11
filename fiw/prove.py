"""Proof by exhaustion that two hexaforth words do the same thing, at 16 bits.

A word here is straight-line and pure: literals and ALU instructions that
touch no memory and no port, with at most a return at the end.  Such a word
reads a fixed number of cells from the top of the data stack, whatever is in
them, so "the same on every state" is "the same for every value of those
cells".  With one cell that is 65,536 states; with two, 4,294,967,296.  Both
are simply run.

What is compared: both depths, and every data-stack cell from the lowest
either word touches to the top.  A word that reads its return address, or
more than two cells, is not proved here (Unprovable).

The semantics are fiw/ref.py's, on arrays; tests/test_prove.py holds the two
together on every pure instruction.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from fiw import asm
from fiw.ref import USES_N

MASK = 0xFFFF
WINDOW = 3                  # data cells under the word that are watched
FILL = (0x1234, 0x5678, 0x9ABC)
EXIT = asm.EXIT


class Unprovable(Exception):
    """Not a straight-line pure word, or one that needs more than exhaustion can give."""


def is_pure(ins: int) -> bool:
    if ins & 0x8000:
        return ins >> 12 & 3 != 3                               # not a variable
    if ins >> 13 & 3 != 3:
        return False                                            # a jump or a call
    inp, out, op = ins >> 10 & 3, ins >> 8 & 3, ins >> 4 & 15
    return inp != asm.IN_MEM and out in (asm.OUT_T, asm.OUT_R) and op not in (asm.OP_LOAD, asm.OP_IOREAD)


def body(code: list[int]) -> list[int]:
    """A word as it is compared: ending in a return (one is added if it has none)."""
    if not code or not all(is_pure(i) for i in code):
        raise Unprovable("not straight-line pure code")
    rets = [k for k, i in enumerate(code) if not i & 0x8000 and i >> 12 & 1]
    if rets not in ([], [len(code) - 1]):
        raise Unprovable("a return that is not at the end")
    return list(code) if rets else list(code) + [EXIT]


@dataclass
class Run:
    D: dict                                                     # data cells by index; arrays
    sp: int
    R: dict
    rsp: int
    low: int = WINDOW                                           # lowest data index touched

    def touch(self, i: int) -> None:
        self.low = min(self.low, i)
        if i < 0:
            raise Unprovable(f"reads more than {WINDOW} cells of the data stack")


def execute(code: list[int], cells: list) -> Run:
    """Run a word's body from a data stack whose top WINDOW cells are `cells` (bottom first).

    The return stack holds the return address and nothing else the word may read."""
    s = Run({i: np.asarray(c, dtype=np.uint32) for i, c in enumerate(cells)}, WINDOW, {}, 1)
    shape = s.D[WINDOW - 1].shape
    const = lambda v: np.full(shape, v, dtype=np.uint32)
    truth = lambda b: np.where(b, np.uint32(MASK), np.uint32(0))
    for ins in body(code):
        if ins & 0x8000:
            value = ((ins & 0xFFF) << (12 * (ins >> 12 & 3))) & MASK
            if ins >> 14 & 1:
                s.touch(s.sp - 1)
                s.D[s.sp - 1] = (s.D[s.sp - 1] + value) & MASK
            else:
                s.D[s.sp] = const(value)
                s.sp += 1
            continue
        ret, inp, out, op = ins >> 12 & 1, ins >> 10 & 3, ins >> 8 & 3, ins >> 4 & 15
        d, r = asm.MOVE_OF[ins >> 2 & 3], asm.MOVE_OF[ins & 3]
        uses_n = inp == asm.IN_N or op in USES_N
        uses_r = inp == asm.IN_R or (r == 1 and out != asm.OUT_R)
        s.touch(s.sp - 1)
        t0 = s.D[s.sp - 1]
        n0 = None
        if uses_n:
            s.touch(s.sp - 2)
            n0 = s.D[s.sp - 2]
        if uses_r and s.rsp <= 1:
            raise Unprovable("reads its return address")
        r0 = s.R[s.rsp - 1] if uses_r else None
        if ret and (s.rsp != 1 or r != -1):
            raise Unprovable("returns with something of its own on the return stack")
        x = (n0, t0, None, r0)[inp]
        t1, n1 = (n0, t0) if op == asm.OP_SWAP else (t0, t0) if op == asm.OP_TN else (t0, n0)
        by = t0 & 63
        if op in (asm.OP_IN, asm.OP_SWAP, asm.OP_TN):
            res = x
        elif op == asm.OP_ADD:
            res = (x + n0) & MASK
        elif op == asm.OP_AND:
            res = x & n0
        elif op == asm.OP_OR:
            res = x | n0
        elif op == asm.OP_XOR:
            res = x ^ n0
        elif op == asm.OP_MUL:
            res = (x * n0) & MASK
        elif op == asm.OP_INV:
            res = ~x & MASK
        elif op == asm.OP_EQ:
            res = truth(x == n0)
        elif op == asm.OP_LT:
            res = truth((n0 ^ 0x8000) < (x ^ 0x8000))
        elif op == asm.OP_ULT:
            res = truth(n0 < x)
        elif op == asm.OP_RSHIFT:
            res = np.where(by < 16, x >> np.minimum(by, 15), 0).astype(np.uint32)
        else:                                                   # OP_LSHIFT
            res = np.where(by < 16, (x << np.minimum(by, 15)) & MASK, 0).astype(np.uint32)
        sp2, rsp2 = s.sp + d, s.rsp + r
        if op in (asm.OP_SWAP, asm.OP_TN) and d > -2:
            s.D[s.sp - 2] = n1
        if op == asm.OP_SWAP and d >= 0:
            s.D[s.sp - 1] = t1
        if out == asm.OUT_T:
            s.touch(sp2 - 1)
            s.D[sp2 - 1] = res
        elif d == 1:
            s.D[sp2 - 1] = t1
        if out == asm.OUT_R:
            if rsp2 <= 1:
                raise Unprovable("writes over its return address")
            s.R[rsp2 - 1] = res
        elif r == 1:
            s.R[rsp2 - 1] = r0
        if sp2 < 0 or rsp2 < 0:
            raise Unprovable("takes more than it was given")
        s.sp, s.rsp = sp2, rsp2
    return s


@dataclass
class Spec:
    """What a word is meant to do: `fn` takes the top `takes` cells (bottom first) and
    returns the cells that replace them."""
    takes: int
    fn: Callable
    says: str = ""


def _spec_run(spec: Spec, cells: list) -> Run:
    cells = [np.asarray(c, dtype=np.uint32) for c in cells]
    got = [np.asarray(v, dtype=np.uint32) & MASK for v in spec.fn(*cells[WINDOW - spec.takes:])]
    D = {i: c for i, c in enumerate(cells[:WINDOW - spec.takes])}
    for i, v in enumerate(got):
        D[WINDOW - spec.takes + i] = np.broadcast_to(v, cells[-1].shape)
    return Run(D, WINDOW - spec.takes + len(got), {}, 0, WINDOW - spec.takes)


def _run(word, cells: list) -> Run:
    return _spec_run(word, cells) if isinstance(word, Spec) else execute(word, cells)


@dataclass
class Verdict:
    proven: bool
    states: int                                                 # how many were run
    inputs: int                                                 # cells the words read
    counterexample: dict | None = None
    notes: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        if self.proven:
            return f"proven: the same on all {self.states:,} states ({self.inputs} cell(s) read)"
        return f"refuted after {self.states:,} states: {self.counterexample}"


def _differ(a: Run, b: Run, low: int):
    """Index of the first state on which the two differ, or None."""
    if (a.sp, a.rsp) != (b.sp, b.rsp):
        return 0
    bad = np.zeros(a.D[WINDOW - 1].shape if WINDOW - 1 in a.D else 1, dtype=bool)
    for i in range(low, a.sp):
        bad = bad | (np.broadcast_to(a.D[i], bad.shape) != np.broadcast_to(b.D[i], bad.shape))
    return int(np.argmax(bad)) if bad.any() else None


def _cells(n: np.ndarray | int, t: np.ndarray | int, shape) -> list:
    out = [np.full(shape, FILL[0], dtype=np.uint32)]
    out.append(np.broadcast_to(np.asarray(n, dtype=np.uint32), shape))
    out.append(np.broadcast_to(np.asarray(t, dtype=np.uint32), shape))
    return out


def equivalent(a, b, rows: int = 64, workers: int = 8) -> Verdict:
    """Are a and b (each code, or a Spec) the same on every state?  By running all of them."""
    probe = _cells(FILL[1], FILL[2], (1,))
    ra, rb = _run(a, probe), _run(b, probe)
    low = min(ra.low, rb.low)
    inputs = WINDOW - low
    if inputs > 2:
        raise Unprovable(f"reads {inputs} cells: {65536 ** inputs:,} states is more than is run here")
    top = np.arange(65536, dtype=np.uint32)

    def example(n, t):
        one = _cells(n, t, (1,))
        xa, xb = _run(a, one), _run(b, one)
        show = lambda r: {"depth": r.sp - WINDOW, "cells": [int(r.D[i][0]) for i in range(low, r.sp)]}
        return {"N": int(n), "T": int(t), "first": show(xa), "second": show(xb)}

    if inputs <= 1:
        cells = _cells(FILL[1], top if inputs else FILL[2], top.shape if inputs else (1,))
        k = _differ(_run(a, cells), _run(b, cells), low)
        n = 65536 if inputs else 1
        return Verdict(k is None, n, inputs, None if k is None else example(FILL[1], k if inputs else FILL[2]))

    def block(start: int):
        ns = np.arange(start, min(start + rows, 65536), dtype=np.uint32)
        n = np.repeat(ns, 65536)
        t = np.tile(top, len(ns))
        k = _differ(_run(a, _cells(n, t, n.shape)), _run(b, _cells(n, t, n.shape)), low)
        return None if k is None else (int(n[k]), int(t[k]))

    done = 0
    with ThreadPoolExecutor(workers) as pool:
        for start, found in zip(range(0, 65536, rows), pool.map(block, range(0, 65536, rows))):
            if found:
                return Verdict(False, done + 1, inputs, example(*found))
            done += min(rows, 65536 - start) * 65536
    return Verdict(True, done, inputs)


# --- the gate ------------------------------------------------------------------

def defined(cells: list[int], image: list[int], code_base: int = 0x4000, forth: int = 0x2000) -> list[list[int]]:
    """The code of each word the kernel has compiled since it was built, oldest first.

    Read out of the machine's own memory: its dictionary is a chain of headers (a link,
    then the execution token) whose newest is in the cell at `forth`; a word's code runs
    from its token to the next word's."""
    tokens, h = [], cells[forth]
    while h and h != image[forth] and len(tokens) < 10_000:
        tokens.append(cells[h + 1] & 0x7FFF)
        h = cells[h]
    tokens = sorted(t for t in tokens if t >= code_base)
    out = []
    for xt, nxt in zip(tokens, tokens[1:] + [None]):
        end = xt
        while (nxt is None or end < nxt) and cells[end]:
            end += 1
        out.append(cells[xt:end])
    return out


def admit(name: str, code: list[int], spec) -> dict:
    """One line of the dictionary's ledger: the word as compiled, and whether it is proved."""
    entry = {"word": name, "code": [f"{i:04x}" for i in code], "meant": getattr(spec, "says", "") or "another word"}
    try:
        v = equivalent(code, spec)
    except Unprovable as e:
        return entry | {"status": "unproved", "why": str(e)}
    return entry | {"status": "proven" if v.proven else "refuted", "states": v.states,
                    "cells_read": v.inputs, "counterexample": v.counterexample}
