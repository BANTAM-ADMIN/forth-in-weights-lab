"""Small hexaforth programs, assembled by hand.  Each halts at a zero cell."""
from fiw import asm
from fiw.asm import (IN_MEM, IN_N, IN_T, OP_ADD, OP_IN, OUT_IO, OUT_T, alu, call, jump, jump0, lit,
                     push, var_fetch, var_store)

PLUS = alu(IN_T, OP_ADD, OUT_T, d=-1)
DUP = alu(IN_T, OP_IN, OUT_T, d=1)
FETCH = alu(IN_MEM, OP_IN, OUT_T)
EMIT = alu(IN_N, OP_IN, OUT_IO, d=-2)        # ( char port -- )
HALT = 0


def at(layout: dict[int, list[int]]) -> list[int]:
    image = [0] * max(a + len(code) for a, code in layout.items())
    for a, code in layout.items():
        image[a:a + len(code)] = code
    return image


def count_up() -> list[int]:
    # -10, and up by one until it is nothing: a loop goes up, as the project's rules say
    return at({0: push(-10) + [lit(1, add=True), DUP, jump0(6), jump(2), HALT]})


def sum_1_to_100() -> list[int]:
    # two of the 4,096 one-instruction variables: 0 is the sum, 1 counts from -100 up to nothing
    loop = 3
    code = push(-100) + [var_store(1)]
    assert len(code) == loop
    code += [var_fetch(1), lit(101, add=True), var_fetch(0), PLUS, var_store(0),
             var_fetch(1), lit(1, add=True), DUP, var_store(1), jump0(loop + 11), jump(loop),
             var_fetch(0), HALT]
    return at({0: code})


def recursive() -> list[int]:
    # f ( n -- 0 ): calls itself until n, which starts at -20, is nothing
    f = 0x10
    return at({0: push(-20) + [call(f), HALT],
               f: [DUP, jump0(f + 4), lit(1, add=True), call(f), asm.EXIT]})


def store_and_return() -> list[int]:
    # a word that is one instruction: store, drop both, return  (0x730B)
    w = 0x10
    return at({0: push(0xBEEF) + push(0x2000) + [call(w)] + push(0x2000) + [FETCH, HALT],
               w: [asm.STORE_EXIT]})


def hello() -> list[int]:
    code: list[int] = []
    for ch in b"hello":
        code += push(ch) + push(0xF1) + [EMIT]
    return at({0: code + [HALT]})


def far_call() -> list[int]:
    # a call into another page is its address and execute; in that page a branch stays in it
    execute, far = 0x20, 0x1000
    return at({0: push(0) + push(far) + [call(execute), HALT],
               execute: [asm.TO_R, asm.EXIT],
               far: push(7) + [jump(0x1000 | 0x010)],
               far + 0x10: [lit(1, add=True), asm.EXIT]})


PROGRAMS: dict[str, list[int]] = {f.__name__: f() for f in (
    count_up, sum_1_to_100, recursive, store_and_return, hello, far_call)}
