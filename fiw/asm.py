"""hexaforth instructions from their fields (vm_instruction.h of the clone).

    literal   15: 1   14: add   13-12: shift (3: a variable)   11-0: value
    branch    15: 0   14-13: type (0 jump, 1 jump-if-zero, 2 call)   12-0: target
    ALU       15: 0   14-13: 3   12: return   11-10: input   9-8: output
              7-4: operation   3-2: data stack movement   1-0: return stack movement
"""

IN_N, IN_T, IN_MEM, IN_R = range(4)
OUT_T, OUT_R, OUT_IO, OUT_MEM = range(4)
(OP_IN, OP_SWAP, OP_TN, OP_ADD, OP_AND, OP_OR, OP_XOR, OP_MUL, OP_INV, OP_EQ, OP_LT, OP_ULT,
 OP_RSHIFT, OP_LSHIFT, OP_LOAD, OP_IOREAD) = range(16)
OUT_OF_SCOPE_OPS: set[int] = set()      # every operation is done; some ports are not (fiw/ref.py)

MOVE_CODE = {0: 0, 1: 1, -1: 3, -2: 2}
MOVE_OF = {v: k for k, v in MOVE_CODE.items()}


def lit(v: int, shift: int = 0, add: bool = False) -> int:
    assert 0 <= v < 4096 and 0 <= shift < 3
    return 0x8000 | (add << 14) | (shift << 12) | v


def var_fetch(i: int) -> int:
    assert 0 <= i < 4096
    return 0x8000 | (3 << 12) | i


def var_store(i: int) -> int:
    assert 0 <= i < 4096
    return 0x8000 | (1 << 14) | (3 << 12) | i


def _branch(kind: int, target: int) -> int:
    assert 0 <= target < 8192
    return (kind << 13) | target


def jump(target: int) -> int:
    return _branch(0, target)


def jump0(target: int) -> int:
    return _branch(1, target)


def call(target: int) -> int:
    return _branch(2, target)


def alu(inp: int, op: int, out: int, d: int = 0, r: int = 0, ret: bool = False) -> int:
    return (3 << 13) | (ret << 12) | (inp << 10) | (out << 8) | (op << 4) \
        | (MOVE_CODE[d] << 2) | MOVE_CODE[r]


def push(v: int) -> list[int]:
    """Instructions that push the 16-bit value v."""
    v &= 0xFFFF
    return [lit(v & 0xFFF)] + ([lit(v >> 12, 1, True)] if v >> 12 else [])


TO_R = alu(IN_T, OP_IN, OUT_R, d=-1, r=1)                   # >r
EXIT = alu(IN_T, OP_IN, OUT_T, r=-1, ret=True)              # exit
STORE_EXIT = alu(IN_N, OP_IN, OUT_MEM, d=-2, r=-1, ret=True)  # ! ;  (0x730B)
assert STORE_EXIT == 0x730B
