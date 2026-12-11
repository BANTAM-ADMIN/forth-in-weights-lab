"""hexaforth-64 in Qwen3.5's layer types (fiw/forth64.py): the circuit against the reference machine, token by token.
Run alone: it needs QwenFX's compiler."""
import pytest

from fiw import asm, forth64
from fiw import spec64 as spec
from fiw.asm import IN_MEM, IN_N, IN_R, IN_T, OUT_MEM, OUT_R, OUT_T, alu, call, jump, jump0, lit, var_fetch, var_store

ADD, DUP, DROP = alu(IN_T, asm.OP_ADD, OUT_T, d=-1), alu(IN_T, asm.OP_IN, OUT_T, d=1), alu(IN_N, asm.OP_IN, OUT_T, d=-1)
INV, FETCH, STORE = alu(IN_T, asm.OP_INV, OUT_T), alu(IN_MEM, asm.OP_IN, OUT_T), alu(IN_N, asm.OP_IN, OUT_MEM, d=-2)
SWAP, OVER = alu(IN_N, asm.OP_SWAP, OUT_T), alu(IN_N, asm.OP_IN, OUT_T, d=1)
BIG = [lit(0xABC, 2), lit(0x123, 1, True), lit(0x456, 0, True)]            # 0xABC123456
op = lambda k: alu(IN_T, k, OUT_T, d=-1)
PROGRAMS = {
    "add": [lit(5), lit(7), ADD, 0],
    "wide_literal_and_doubling": BIG + [DUP, ADD, DUP, ADD, DUP, ADD, DUP, ADD] * 7 + [0],                 # past 64 bits: it wraps there
    "variables": BIG + [var_store(3), var_fetch(3), var_fetch(3), ADD, var_store(4), var_fetch(4), 0],
    "count_down": [lit(3), DUP, jump0(8), INV, lit(1, 0, True), INV, jump(1), 0, 0],                       # x - 1 is not(not x + 1)
    "call_and_return": [call(4), lit(1), ADD, 0, lit(9), lit(2), ADD, asm.EXIT],
    "store_and_fetch": BIG + [lit(64), STORE, lit(64), FETCH, lit(65), FETCH, 0],
    "logic": BIG + [lit(0xF0F), op(asm.OP_AND)] + BIG + [lit(0xF0F), op(asm.OP_OR)] + BIG + [lit(0xF0F), op(asm.OP_XOR), INV, 0],
    "compare": BIG + [DUP, op(asm.OP_EQ)] + BIG + [lit(7), op(asm.OP_LT)] + [lit(7)] + BIG + [op(asm.OP_ULT), lit(5), INV, lit(3), op(asm.OP_LT),
                      lit(5), INV, lit(3), op(asm.OP_ULT), 0],
    "shifts": [lit(1), lit(40), alu(IN_N, asm.OP_LSHIFT, OUT_T, d=-1), DUP, lit(33), alu(IN_N, asm.OP_RSHIFT, OUT_T, d=-1),
               lit(0xFFF), lit(63), alu(IN_N, asm.OP_LSHIFT, OUT_T, d=-1), lit(63), alu(IN_N, asm.OP_RSHIFT, OUT_T, d=-1), 0],
    "multiply": [lit(7), lit(6), op(asm.OP_MUL)] + BIG + BIG + [op(asm.OP_MUL), DUP, op(asm.OP_MUL), DUP, op(asm.OP_MUL),
                 lit(0), INV, DUP, op(asm.OP_MUL), lit(0), INV, lit(0xFFF, 2), op(asm.OP_MUL), lit(3), lit(1, 2), lit(20), alu(IN_N, asm.OP_LSHIFT, OUT_T, d=-1),
                 lit(5, 0, True), DUP, op(asm.OP_MUL), 0],
    "stack_moves": [lit(1), lit(2), SWAP, OVER, alu(IN_T, asm.OP_IN, OUT_R, d=-1, r=1), DROP, alu(IN_R, asm.OP_IN, OUT_T, d=1, r=-1), 0],
}
SMALL = forth64.build(forth64.SMALL)


def test_the_circuit_is_built():
    print(SMALL.stats())


@pytest.mark.parametrize("name", PROGRAMS)
def test_the_circuit_writes_the_program_exactly_in_bfloat16(name):
    tokens, _ = forth64.run(forth64.pack(PROGRAMS[name]))
    got = forth64.compare(SMALL, tokens)
    print(name, got)
    assert got["wrong"] == 0 and got["compared"] > 8, (name, got)


def test_the_kernel_boots_in_the_circuit():
    """hexaforth's own 64-bit kernel, unmodified, to its first prompt.  Every value checked to be exact in bfloat16."""
    full = forth64.build()
    print(full.stats())
    tokens, out = forth64.run(forth64.kernel_image(), b"\n")
    got = forth64.compare(full, tokens)
    print(out, got)
    assert out == b"  ok\r\n" and got["wrong"] == 0 and got["compared"] == 20962
