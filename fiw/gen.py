"""Cases: a program that builds a machine state and then runs one instruction.

The state is built with instructions that are themselves in scope (literals
and >r), so a case is an ordinary image run from reset.  Values are arranged
so that the instruction under test fetches, stores and returns inside memory,
since anything else is undefined and the strict vm.c stops at it.
"""
import random

from fiw import asm, spec

LOW_ADDR = 0x800            # data addresses are kept above any prefix
KEYS = b"K"                 # what is typed, for the cases that read a key
DEPTH_MIN, DEPTH_MAX = 4, 250


def in_scope_alu() -> list[int]:
    return [0x6000 | i for i in range(8192) if (i >> 4 & 15) not in asm.OUT_OF_SCOPE_OPS]


def _depth(rng: random.Random, small: bool = False) -> int:
    if small:
        return rng.randint(DEPTH_MIN, 8)
    return rng.randint(DEPTH_MIN, 10) if rng.random() < 0.85 else rng.randint(11, DEPTH_MAX)


def _addr(rng: random.Random) -> int:
    return spec.MEM_CELLS - 1 if rng.random() < 0.05 else rng.randrange(LOW_ADDR, spec.MEM_CELLS)


def _value(rng: random.Random) -> int:
    return rng.choice([0, 1, 0x7FFF, 0x8000, 0xFFFF]) if rng.random() < 0.2 else rng.randrange(1 << 16)


def build(ins: int, ds: list[int], rs: list[int], mem: dict[int, int],
          origin: int = 0) -> tuple[list[int], int, tuple[int, int]]:
    """(image, steps, (data depth, return depth)) for one instruction run from the given stacks."""
    prefix: list[int] = []
    if origin:                                  # get to the page the code is on: push, >r, exit
        # (a cell is left under it all, since exit rewrites the top of the data stack)
        prefix += asm.push(0) + asm.push(origin) + [asm.TO_R, asm.EXIT]
    body: list[int] = []
    for v in rs:
        body += asm.push(v) + [asm.TO_R]
    for v in ds:
        body += asm.push(v)
    body.append(ins)
    assert len(prefix) <= origin or not origin
    assert origin + len(body) <= LOW_ADDR + origin
    size = max([origin + len(body)] + [a + 1 for a in mem])
    image = [0] * size
    for a, v in mem.items():
        image[a] = v
    image[:len(prefix)] = prefix
    image[origin:origin + len(body)] = body
    return image, len(prefix) + len(body), (len(ds), len(rs))


def alu_case(ins: int, rng: random.Random, small: bool = False) -> tuple[list[int], int, tuple[int, int]]:
    inp, out, op = ins >> 10 & 3, ins >> 8 & 3, ins >> 4 & 15
    ret = ins >> 12 & 1
    ds = [_value(rng) for _ in range(_depth(rng, small))]
    rs = [_value(rng) for _ in range(_depth(rng, small))]
    mem: dict[int, int] = {}
    t1_at = -2 if op == asm.OP_SWAP else -1
    if op in (asm.OP_RSHIFT, asm.OP_LSHIFT) and rng.random() < 0.8:
        ds[-1] = rng.randrange(18)              # mostly shifts that leave something
    if inp == asm.IN_MEM:
        ds[-1] = _addr(rng)
    if out == asm.OUT_MEM:
        ds[t1_at] = _addr(rng)
    if op == asm.OP_LOAD:
        if inp == asm.IN_N:
            ds[-2] = _addr(rng)
        elif inp == asm.IN_T:
            ds[-1] = _addr(rng)
        elif inp == asm.IN_R:
            rs[-1] = _addr(rng)
    if ret:
        rs[-1] = _addr(rng)
    if out == asm.OUT_IO:
        ds[t1_at] = spec.PORT_EMIT
    port = rng.choice([spec.PORT_KEY, spec.PORT_KEYQ, spec.PORT_SP, spec.PORT_RSP])
    if op == asm.OP_IOREAD:                     # IN is the port; where that cannot be, the case faults
        if inp == asm.IN_N:
            ds[-2] = port
        elif inp == asm.IN_T:
            ds[-1] = port
        elif inp == asm.IN_R:
            rs[-1] = port
    if inp == asm.IN_MEM:
        mem[ds[-1]] = port if op == asm.OP_IOREAD else _addr(rng) if op == asm.OP_LOAD else _value(rng)
    if op == asm.OP_LOAD:
        x = (ds[-2], ds[-1], mem.get(ds[-1], 0), rs[-1])[inp]
        mem.setdefault(x, _value(rng))
    return build(ins, ds, rs, mem)
