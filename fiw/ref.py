"""16-bit Forth, in Python, as a machine that writes its own trace.

The semantics are vm.c's (lines 289-496 of the clone).  vm.c keeps the top of
each stack in a register; here a stack is its array and nothing else: the top
of the data stack is cells[DS + sp - 1].  Which cells a record writes depends
only on the bits of the instruction, never on values.
"""
from fiw import asm, spec
from fiw.oracle import State
from fiw.spec import DS, INP, MASK, MEM, MEM_CELLS, OUTC, PC, RS, RSP, SP, TAPE


class OutOfScope(Exception):
    """An instruction this project does not implement yet."""


class EndOfInput(Exception):
    """A key was asked for and the text has all been read."""


class Stopped(Exception):
    """What the strict vm.c stops at: a fetch, store or jump outside memory."""


class Undefined(Stopped):
    """A stack past either end.  vm.c does not say what happens, so nothing is compared."""


USES_N = {asm.OP_SWAP, asm.OP_TN, asm.OP_ADD, asm.OP_AND, asm.OP_OR, asm.OP_XOR, asm.OP_MUL,
          asm.OP_EQ, asm.OP_LT, asm.OP_ULT}


def signed(x: int) -> int:
    return x - 0x10000 if x & 0x8000 else x


def branch_target(pc: int, target: int) -> int:
    return (pc & ~0xFFF) | (target & 0xFFF) if target & 0x1000 else target


def encode(writes: list[tuple[int, int]]) -> list[int]:
    out = []
    for a, v in writes:
        out += [spec.addr_token(a), spec.val_token(v)]
    return out + [spec.STEP]


def snapshot_tokens(cells: list[int]) -> list[int]:
    """A boot record that is a whole machine: every cell that is not 0, then the depths and
    the program counter.  The first record of a run is this for the image and the text; a
    later one starts a new trace where an old one left off (Machine.resume)."""
    last = (SP, RSP, PC)
    writes = [(a, v) for a, v in enumerate(cells) if v and a not in last and a != OUTC]
    return [spec.BOOT] + encode(writes + [(a, cells[a]) for a in last])


def replay(tokens: list[int]) -> list[int]:
    cells = [0] * spec.NUM_CELLS
    addr = None
    for t in tokens:
        if spec.is_addr(t):
            addr = t - spec.ADDR_BASE
        elif spec.is_val(t):
            cells[addr] = t - spec.VAL_BASE
    return cells


def state(cells: list[int], halted: bool = False) -> State:
    out = bytes()
    return State(cells[PC], cells[DS:DS + cells[SP]], cells[RS:RS + cells[RSP]],
                 cells[MEM:MEM + MEM_CELLS], out, halted, park=(cells[DS - 1], cells[RS - 1]))


class Machine:
    def __init__(self, image: list[int], keys: bytes = b""):
        assert len(image) <= MEM_CELLS
        # the cell after the text has to be there and be 0: that is how its end is seen
        assert len(keys) < spec.TAPE_CELLS and 0 not in keys
        self.cells = [0] * spec.NUM_CELLS
        self.cells[MEM:MEM + len(image)] = image
        self.cells[TAPE:TAPE + len(keys)] = keys
        self.tokens = snapshot_tokens(self.cells)
        self.ended = False                      # halted by asking for a key when none is left
        self.records: list[list[int]] = []
        self.out = bytearray()
        self.halted = False

    @classmethod
    def resume(cls, before: "Machine", keys: bytes | None = None) -> "Machine":
        """A new trace that starts where `before` is: its boot record is that machine's cells.

        Nothing is carried over but the cells, and they are what the old trace says they
        are (replay).  With keys, the keyboard is given new text: the tape is that text
        and none of it has been read."""
        m = cls.__new__(cls)
        m.cells = list(before.cells)
        m.cells[OUTC] = 0
        if keys is not None:
            assert len(keys) < spec.TAPE_CELLS and 0 not in keys
            m.cells[TAPE:TAPE + spec.TAPE_CELLS] = list(keys) + [0] * (spec.TAPE_CELLS - len(keys))
            m.cells[INP] = 0
        m.tokens = snapshot_tokens(m.cells)
        m.records, m.out, m.halted, m.ended = [], bytearray(), False, False
        return m

    # --- helpers ---------------------------------------------------------------
    def _load(self, a: int) -> int:
        if a >= MEM_CELLS:
            raise Stopped(f"fetch outside memory at {a:#x}")
        return self.cells[MEM + a]

    def _finish(self, record: list[int]) -> list[int]:
        self.tokens += record
        self.records.append(record)
        return record

    def state(self) -> State:
        s = state(self.cells, self.halted)
        s.out = bytes(self.out)
        return s

    # --- one instruction ---------------------------------------------------------
    def step(self) -> list[int]:
        if self.halted:
            return []
        c = self.cells
        pc, sp, rsp = c[PC], c[SP], c[RSP]
        if pc >= MEM_CELLS:
            raise Stopped(f"execution outside memory at {pc:#x}")
        ins = c[MEM + pc]
        if ins == 0:
            self.halted = True
            return self._finish([spec.HALT])
        try:
            writes = self._execute(ins, pc, sp, rsp)
        except EndOfInput:
            self.halted = self.ended = True
            return self._finish([spec.HALT])
        except OutOfScope:
            self.halted = True
            self._finish([spec.FAULT])
            raise
        for a, v in writes:
            if a == OUTC:
                self.out.append(v)
            c[a] = v
        return self._finish(encode(writes))

    def _execute(self, ins: int, pc: int, sp: int, rsp: int) -> list[tuple[int, int]]:
        c = self.cells
        t0 = c[DS + sp - 1]                                     # at depth 0 this is the park cell
        n0 = c[DS + sp - 2] if sp >= 1 else 0
        r0 = c[RS + rsp - 1]
        nxt = pc + 1

        def depth(x: int) -> int:
            if not 0 <= x <= spec.STACK_CELLS:
                raise Undefined("a stack past its end")
            return x

        if ins & 0x8000:                                        # literal or variable
            v, shift, add = ins & 0xFFF, ins >> 12 & 3, ins >> 14 & 1
            if shift == 3:
                a = spec.VAR_BASE + v
                if not add:
                    depth(sp + 1)
                    return [(DS + sp, self._load(a)), (SP, sp + 1), (PC, nxt)]
                self._load(a)
                return [(MEM + a, t0), (SP, depth(sp - 1)), (PC, nxt)]
            value = (v << (12 * shift)) & MASK
            if not add:
                depth(sp + 1)
                return [(DS + sp, value), (SP, sp + 1), (PC, nxt)]
            return [(DS + sp - 1, (t0 + value) & MASK), (PC, nxt)]

        kind, target = ins >> 13 & 3, ins & 0x1FFF
        if kind == 0:                                           # jump
            return [(PC, branch_target(pc, target))]
        if kind == 1:                                           # jump if zero
            return [(SP, depth(sp - 1)), (PC, branch_target(pc, target) if t0 == 0 else nxt)]
        if kind == 2:                                           # call
            depth(rsp + 1)
            return [(RS + rsp, nxt), (RSP, rsp + 1), (PC, branch_target(pc, target))]

        ret, inp, out, op = ins >> 12 & 1, ins >> 10 & 3, ins >> 8 & 3, ins >> 4 & 15
        d, r = asm.MOVE_OF[ins >> 2 & 3], asm.MOVE_OF[ins & 3]
        if sp == 0 and (inp == asm.IN_N or op in USES_N):       # there is nothing under the park cell
            raise Undefined("below the data stack")
        x = (n0, t0, None, r0)[inp]
        if x is None:
            x = self._load(t0)
        inp_at = c[INP]
        t1, n1 = (n0, t0) if op == asm.OP_SWAP else (t0, t0) if op == asm.OP_TN else (t0, n0)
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
        elif op == asm.OP_INV:
            res = ~x & MASK
        elif op == asm.OP_EQ:
            res = MASK if x == n0 else 0
        elif op == asm.OP_LT:
            res = MASK if signed(n0) < signed(x) else 0
        elif op == asm.OP_ULT:
            res = MASK if n0 < x else 0
        elif op == asm.OP_MUL:
            res = (x * n0) & MASK
        elif op == asm.OP_RSHIFT:                               # by T; 16 or more leaves 0
            res = x >> (t0 & 63)
        elif op == asm.OP_LSHIFT:
            res = (x << (t0 & 63)) & MASK
        elif op == asm.OP_LOAD:
            res = self._load(x)
        else:                                                   # OP_IOREAD: the port is IN
            if x == spec.PORT_KEYQ:
                res = MASK
            elif x == spec.PORT_KEY:
                res = c[TAPE + inp_at]
                if res == 0:
                    raise EndOfInput
                inp_at += 1
            elif x == spec.PORT_SP:                             # the depth as the instruction finds it
                res = sp
            elif x == spec.PORT_RSP:
                res = rsp
            else:
                raise OutOfScope(f"read of port {x:#x}")
        port = t1 if out == asm.OUT_IO else None
        if port is not None and port not in (spec.PORT_EMIT, spec.PORT_SP, spec.PORT_RSP):
            raise OutOfScope(f"port {t1:#x}")
        if out == asm.OUT_MEM and t1 >= MEM_CELLS:
            raise Stopped(f"store outside memory at {t1:#x}")
        sp2, rsp2 = depth(sp + d), depth(rsp + r)
        new_pc = r0 if ret else nxt
        if new_pc >= MEM_CELLS:
            raise Stopped(f"execution outside memory at {new_pc:#x}")

        ds: dict[int, int] = {}
        if op in (asm.OP_SWAP, asm.OP_TN) and d > -2:
            ds[sp - 2] = n1
        if op == asm.OP_SWAP and d >= 0:
            ds[sp - 1] = t1
        if out == asm.OUT_T:
            ds[sp2 - 1] = res
        elif d == 1:
            ds[sp2 - 1] = t1
        rs: dict[int, int] = {}
        if out == asm.OUT_R:
            rs[rsp2 - 1] = res
        elif r == 1:
            rs[rsp2 - 1] = r0
        if min(ds, default=0) < -1 or min(rs, default=0) < -1:
            raise Undefined("a stack past its end")

        # A write to a depth port: the instruction's own movement is made, and then the
        # depth is what was written.  vm.c keeps the top of a stack in a register, so the
        # cells above the top are not what they are here; a depth is only ever lowered.
        set_sp, set_rsp = port == spec.PORT_SP, port == spec.PORT_RSP
        if (set_sp and res > sp2) or (set_rsp and res > rsp2):
            raise Undefined("a stack's depth raised through its port")
        if set_sp:
            sp2 = res
        if set_rsp:
            rsp2 = res

        writes = [(DS + i, ds[i]) for i in sorted(ds)] + [(RS + i, rs[i]) for i in sorted(rs)]
        if out == asm.OUT_MEM:
            writes.append((MEM + t1, res))
        if port == spec.PORT_EMIT:
            writes.append((OUTC, res & 0xFF))
        if op == asm.OP_IOREAD:                                 # written whether or not a key was taken
            writes.append((INP, inp_at))
        if d or set_sp:
            writes.append((SP, sp2))
        if r or set_rsp:
            writes.append((RSP, rsp2))
        return writes + [(PC, new_pc)]
