"""hexaforth-64 as a circuit in Qwen3.5's own layer types.  Design: docs/design-forth64.md.

    python -m fiw.forth64

fiw/forth35.py is the 16-bit machine, and this is that circuit made wide.  What is the same: the machine's cells
live in the running state of Gated DeltaNet heads; its logic is SwiGLU units; at ``STEP`` the operands are read and
latched, and every token of the record that follows is worked out from the latch.

What is different:

  - a cell of memory or of a stack is 64 bits and is written as an address and four values of 16 bits.  It is kept
    as four rows, one in each of four heads; the head a value goes to is the one for which quarter it is;
  - the address a value belongs to may be four tokens back, so it is kept in a register written at every ``ADDR``;
  - the program counter counts instructions, four to a cell: its low two bits say which quarter is fetched;
  - the arithmetic is sixteen base-16 digits wide.

Not here: FAULT.
"""
import os
import sys

import numpy as np

for _name in [m for m in sys.modules if m == "chipformer" or m.startswith("chipformer.")]:
    del sys.modules[_name]
sys.path.insert(0, os.environ.get("QWENFX", "/qwenfx"))

from chipformer.q35.ir import Chan, Target, evaluate
from chipformer.q35.prims import Circ, from_bits

from fiw import asm
from fiw import spec64 as spec

LAG, LAG2, LAG3 = (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0)      # one, two and three tokens before this one
HI = spec.DS - 1                                # the data stack's park cell; memory's addresses are below it
assert HI == 1 << 13
W, Q = spec.CELL_BITS, spec.LIMBS
FAM = {"VAL": 0, "ALO": 1, "AHI": 2, "STEP": 3, "BOOT": 4, "HALT": 5, "FAULT": 6}
NFAM, NPAY = 3, 16
CODE_AMP, KAPPA = 128, 2.0 ** -20
SLOTS = ["D-2", "D-1", "D0", "D+1", "RS", "MW", "OUT", "INP", "SP", "RSP", "PC"]      # the order a record writes in
WIDE = {"D-2", "D-1", "D0", "D+1", "RS", "MW"}                                        # written as four values
# Pages of 128 cells that are kept.
# Cells 0x000-0x5FF hold the kernel's code, 0x800-0xEFF its variables and dictionary; words defined at the prompt are
# compiled from cell 0x1000 (instruction 0x4000, the pages MODEL.md gives to code compiled at run time).
RUNTIME = [0x1000 + p * 128 for p in range(4)]
CODE = [p * 128 for p in range(12)] + RUNTIME   # where instructions are fetched from
PAGES = CODE + [0x800 + p * 128 for p in range(14)]
SMALL = [0, spec.VAR_BASE]                      # enough for the small programs


def code_of(t: int) -> tuple[int, int]:
    if spec.is_val(t):
        return FAM["VAL"], t - spec.VAL_BASE
    if spec.is_addr(t):
        a = t - spec.ADDR_BASE
        return (FAM["ALO"], a) if a < HI else (FAM["AHI"], a - HI)
    return {spec.STEP: FAM["STEP"], spec.BOOT: FAM["BOOT"], spec.HALT: FAM["HALT"], spec.FAULT: FAM["FAULT"]}[t], 0


def token_of(fam: int, pay: int) -> int:
    if fam == FAM["VAL"]:
        return spec.val_token(pay)
    if fam in (FAM["ALO"], FAM["AHI"]):
        a = pay + (HI if fam == FAM["AHI"] else 0)
        return spec.addr_token(a) if a < spec.NUM_CELLS else -1
    return {FAM["STEP"]: spec.STEP, FAM["BOOT"]: spec.BOOT, FAM["HALT"]: spec.HALT, FAM["FAULT"]: spec.FAULT}.get(fam, -1)


def build(pages: list[int] = PAGES, code_pages: list[int] | None = None, value_heads: int = 16) -> Circ:
    code_pages = [p for p in pages if p in CODE] if code_pages is None else code_pages
    c = Circ(Target(key_heads=16, value_heads=value_heads, intermediate=9216))
    one = c.one
    f = lambda name, fn: c.token_feature(name, fn, full=True)
    lit = lambda b, v: b if v else one - b
    match = lambda bits, value, extra=(): (sum((lit(b, value >> i & 1) for i, b in enumerate(bits)), sum(extra, 0 * one))
                                           - (len(bits) + len(extra) - 1))       # 1 if every bit agrees, else 0 or less
    addr = lambda t: t - spec.ADDR_BASE if spec.is_addr(t) else None
    in_ds = lambda a: a is not None and HI <= a <= HI + spec.STACK_CELLS
    in_rs = lambda a: a is not None and spec.RS - 1 <= a < spec.PC
    in_tape = lambda a: a is not None and spec.TAPE <= a < spec.TAPE + spec.TAPE_CELLS
    low = lambda a: a if a < HI else a - HI

    # --- what a token says ----------------------------------------------------
    is_val, is_addr = f("is_val", lambda t: int(spec.is_val(t))), f("is_addr", lambda t: int(spec.is_addr(t)))
    is_step = f("is_step", lambda t: int(t == spec.STEP))
    vb = [f(f"v{i}", lambda t, i=i: (t - spec.VAL_BASE) >> i & 1 if spec.is_val(t) else 0) for i in range(16)]
    ab = [f(f"a{i}", lambda t, i=i: low(addr(t)) >> i & 1 if spec.is_addr(t) else 0) for i in range(13)]
    kinds = {"lo": f("a_lo", lambda t: int(spec.is_addr(t) and addr(t) < HI)), "ds": f("a_ds", lambda t: int(in_ds(addr(t)))),
             "rs": f("a_rs", lambda t: int(in_rs(addr(t)))), "tape": f("a_tape", lambda t: int(in_tape(addr(t))))}
    kinds.update({n: f(f"a_{n}", lambda t, cell=cell: int(addr(t) == cell))
                  for n, cell in (("pc", spec.PC), ("sp", spec.SP), ("rsp", spec.RSP), ("out", spec.OUTC), ("inp", spec.INP))})
    tb = [f(f"tape{i}", lambda t, i=i: (addr(t) - spec.TAPE) >> i & 1 if in_tape(addr(t)) else 0) for i in range(10)]
    rsb = [f(f"rs{i}", lambda t, i=i: (addr(t) - (spec.RS - 1)) >> i & 1 if in_rs(addr(t)) else 0) for i in range(9)]
    dsb1 = [f(f"ds1{i}", lambda t, i=i: (addr(t) - HI + 1) >> i & 1 if in_ds(addr(t)) else 0) for i in range(9)]
    code = [f(f"code{i}", lambda t, i=i: CODE_AMP * (2 * ((code_of(t)[0] | code_of(t)[1] << NFAM) >> i & 1) - 1))
            for i in range(NFAM + NPAY)]
    value = {2 + i: vb[i] for i in range(16)}                   # a row's data: the VAL token's 16 bits

    # --- the address in hand, and which quarter of its value this is ------------
    said_addr = list(kinds.values()) + ab + tb + rsb + dsb1
    kept = c.slot_head("named", {0: is_addr}, {0: one}, {2 + j: e for j, e in enumerate(said_addr)}, one, gate=is_val)
    named = [a + b for a, b in zip(said_addr, kept)]            # at an ADDR token its own; at a VAL token the one before
    nk = dict(zip(kinds, named[:len(kinds)]))
    rest = named[len(kinds):]
    nab, ntb, nrsb, ndsb1 = rest[:13], rest[13:23], rest[23:32], rest[32:41]
    back = c.slot_head("back", {0: one}, {0: one}, {2: Chan(is_val, LAG), 3: Chan(is_val, LAG2), 4: Chan(is_val, LAG3)},
                       Chan(one, LAG))
    qh = [c.and_([is_val, one - back[0]], "q0"), c.and_([is_val, back[0], one - back[1]], "q1"),
          c.and_([is_val, back[0], back[1], one - back[2]], "q2"), c.and_([is_val, back[0], back[1], back[2]], "q3")]
    wide = nk["lo"] + nk["ds"] + nk["rs"]                       # the address in hand is a cell of 64 bits

    # --- registers ----------------------------------------------------------------
    reg = lambda name: c.slot_head(name, {0: match([], 0, [nk[name], qh[0]])}, {0: one}, value, one)
    pc_now, sp_now, rsp_now, inp_now = reg("pc"), reg("sp"), reg("rsp"), reg("inp")

    # --- the cells: four rows each, in four heads ---------------------------------
    def stack(name, flag, key_bits, depth_bits):
        out = []
        for q in range(Q):
            out += c.slot_head(f"{name}.{q}", {r: match(key_bits, r, [flag, qh[q]]) for r in range(128)},
                               {r: match(depth_bits[:9], r) for r in range(128)}, value, one)
        return out

    def memory(name, where, bases):
        """The cell at `where` (13 bits), all 64 bits of it: a head for each page and each quarter."""
        out = None
        for base in bases:
            got = []
            for q in range(Q):
                got += c.slot_head(f"{name}@{base:x}.{q}", {r: match(nab, base + r, [nk["lo"], qh[q]]) for r in range(128)},
                                   {r: match(where, base + r) for r in range(128)}, value, one)
            out = got if out is None else [x + y for x, y in zip(out, got)]
        return out

    T0 = stack("T", nk["ds"], nab[:9], sp_now)                  # the cell at depth: the top
    N0 = stack("N", nk["ds"], ndsb1, sp_now)                    # keyed one higher, so the same question finds the cell under it
    R0 = stack("R", nk["rs"], nrsb, rsp_now)
    cell0 = memory("ins", pc_now[2:15], code_pages)             # the cell the program counter is in
    ins0 = c.select_bits([([lit(pc_now[0], q & 1), lit(pc_now[1], q >> 1)], cell0[16 * q:16 * q + 16]) for q in range(Q)], 16, "ins0")
    key0 = None                                                 # the next character on the keyboard tape
    for h in range(spec.TAPE_CELLS // 128):
        got = c.slot_head(f"tape{h}", {r: match(ntb, h * 128 + r, [nk["tape"], qh[0]]) for r in range(128)},
                          {r: match(inp_now[:10], h * 128 + r) for r in range(128)}, {2 + k: vb[k] for k in range(8)}, one)
        key0 = got if key0 is None else [x + y for x, y in zip(key0, got)]

    def fields(i):
        n = lambda k: one - i[k]
        alu = [n(15), i[14], i[13]]
        return {
            "alu": alu, "n": n,
            "op": lambda k: alu + [lit(i[4 + j], k >> j & 1) for j in range(4)],
            "inp": lambda k: [lit(i[10], k & 1), lit(i[11], k >> 1)],
            "out": lambda k: [lit(i[8], k & 1), lit(i[9], k >> 1)],
            "d": lambda d: [lit(i[2], asm.MOVE_CODE[d] & 1), lit(i[3], asm.MOVE_CODE[d] >> 1)],
            "r": lambda r: [lit(i[0], asm.MOVE_CODE[r] & 1), lit(i[1], asm.MOVE_CODE[r] >> 1)],
            "shift": lambda s: [lit(i[12], s & 1), lit(i[13], s >> 1)],
            "var": [i[15], i[13], i[12]],
        }

    F0 = fields(ins0)
    assert spec.VAR_BASE == 1 << 11
    var_cell = lambda i: i[:11] + [one - i[11], i[11]]          # VAR_BASE + the instruction's low 12 bits: 2,048 more
    where = c.select_bits([(F0["var"], var_cell(ins0)),
                           (F0["op"](asm.OP_LOAD) + F0["inp"](asm.IN_N), N0[:13]),
                           (F0["op"](asm.OP_LOAD) + F0["inp"](asm.IN_T), T0[:13]),
                           (F0["op"](asm.OP_LOAD) + F0["inp"](asm.IN_R), R0[:13]),
                           (F0["alu"] + F0["inp"](asm.IN_MEM), T0[:13])], 13, "where")
    M0 = memory("mem", where, pages)

    # --- the latch: written at STEP, read by every token of the record ----------
    latch = lambda name, bits: c.slot_head(name, {0: is_step}, {0: one}, {2 + j: e for j, e in enumerate(bits)}, one)
    L = latch("latch", ins0 + pc_now + sp_now[:8] + rsp_now[:8] + inp_now[:10] + key0)
    i, pc, sp, rsp, inp, key = L[:16], L[16:32], L[32:40], L[40:48], L[48:58], L[58:66]
    T, N, R, M = latch("latchT", T0), latch("latchN", N0), latch("latchR", R0), latch("latchM", M0)
    F = fields(i)
    n, ALU, OP, INP, OUT, D, RM = F["n"], F["alu"], F["op"], F["inp"], F["out"], F["d"], F["r"]
    LITPUSH = lambda s: [i[15], n(14)] + F["shift"](s)
    LITADD = lambda s: [i[15], i[14]] + F["shift"](s)
    VARFETCH, VARSTORE = [i[15], n(14), i[13], i[12]], [i[15], i[14], i[13], i[12]]
    JUMP, JUMP0, CALL = [n(15), n(14), n(13)], [n(15), n(14), i[13]], [n(15), i[14], n(13)]
    others = lambda o: [k for k in range(4) if k != o]

    def bits_of(z, add, lo, hi, nbits, name):
        """Bits of z + add, for a whole number z in lo..hi (0 where z + add is below 0)."""
        out = []
        for j in range(nbits):
            terms, m = [], max(lo + add, 0) >> (j + 1)
            while (a := (m << (j + 1)) + (1 << j)) <= hi + add:
                terms += c.t_in(z, a - add, a + (1 << j) - add, lo, hi)
                m += 1
            out.append(c.node(terms, f"{name}.b{j}"))
        return out

    DIG = W // 4

    def adder(A, B, name):
        """64-bit sum, a base-16 digit at a time: sums of digits, then every carry at once, then the digits."""
        s = [from_bits(A[4 * k:4 * k + 4]) + from_bits(B[4 * k:4 * k + 4]) for k in range(DIG)]
        g = [c.node(c.t_ge(s[k], 16, 0, 30), f"{name}.g{k}") for k in range(DIG - 1)]
        p = [c.node(c.t_eq(s[k], 15, 0, 30), f"{name}.p{k}") for k in range(DIG - 1)]
        carry = [0 * one] + [c.node([t for j in range(k) for t in c.t_and([g[j]] + p[j + 1:k])], f"{name}.c{k}") for k in range(1, DIG)]
        return [b for k in range(DIG) for b in bits_of(s[k] + carry[k], 0, 0, 31, 4, f"{name}.d{k}")]

    halt = c.and_([n(k) for k in range(16)], "halt")
    t_zero = c.and_([one - b for b in T], "t_zero")
    swap = c.and_(OP(asm.OP_SWAP), "swap")
    x = c.select_bits([(ALU + INP(asm.IN_N), N), (ALU + INP(asm.IN_T), T), (ALU + INP(asm.IN_MEM), M),
                       (ALU + INP(asm.IN_R), R)], W, "x")
    lv = c.select_bits([([i[15]] + F["shift"](s), [0] * (12 * s) + i[:12]) for s in range(3)], 36, "lv") + [0] * (W - 36)
    num = lambda bits: from_bits(bits)
    sp_plus = {d: sp if d == 0 else bits_of(num(sp), d, 0, 127, 9, f"sp{d:+d}") for d in (-2, -1, 0, 1)}
    rsp_plus = {r: rsp if r == 0 else bits_of(num(rsp), r, 0, 127, 9, f"rsp{r:+d}") for r in (-2, -1, 0, 1)}
    rs_cell = {r: bits_of(num(rsp), 257 + r, 0, 127, 10, f"rs_cell{r:+d}") for r in (-2, -1, 0, 1)}

    def plus_one(bits, name):
        out = [one - bits[0]]
        for j in range(1, len(bits)):
            under = c.and_(bits[:j], f"{name}.under{j}")
            out.append(c.node(c.t_and([one - bits[j], under]) + c.t_and([bits[j], one - under]), f"{name}.b{j}"))
        return out

    pc1, inp1 = plus_one(pc, "pc+1"), plus_one(inp, "inp+1")
    target = i[:12] + [c.and_([i[12], pc[k]], f"page{k}") for k in range(12, 16)]      # bit 12 set: stay in this page
    equals = lambda bits, v: [lit(b, v >> k & 1) for k, b in enumerate(bits)]

    # the ports: what is read, what is written to
    READ = OP(asm.OP_IOREAD)
    is_key, is_keyq = c.and_(READ + equals(x, spec.PORT_KEY), "is_key"), c.and_(READ + equals(x, spec.PORT_KEYQ), "is_keyq")
    read_sp, read_rsp = c.and_(READ + equals(x, spec.PORT_SP), "read_sp"), c.and_(READ + equals(x, spec.PORT_RSP), "read_rsp")
    no_key = c.and_([is_key] + [one - b for b in key], "no_key")
    dead = halt + no_key
    TO_IO = ALU + OUT(asm.OUT_IO)
    to_port = lambda v, name: c.node(c.t_and(OP(asm.OP_SWAP) + OUT(asm.OUT_IO) + equals(N, v))
                                     + c.t_and([one - swap] + TO_IO + equals(T, v)), name)
    emit, set_sp, set_rsp = to_port(spec.PORT_EMIT, "emit"), to_port(spec.PORT_SP, "set_sp"), to_port(spec.PORT_RSP, "set_rsp")

    # --- the arithmetic ---------------------------------------------------------
    both = [c.and_([x[k], N[k]], f"and{k}") for k in range(W)]
    total, lit_total = adder(x, N, "add"), adder(T, lv, "litadd")
    digit = lambda bits, k: from_bits(bits[4 * k:4 * k + 4])
    same = [c.node(c.t_eq(digit(x, k) - digit(N, k), 0, -15, 15), f"same{k}") for k in range(DIG)]
    more = [c.node(c.t_ge(digit(x, k) - digit(N, k), 1, -15, 15), f"more{k}") for k in range(DIG)]     # N's digit is the smaller
    top = digit(x, DIG - 1) - digit(N, DIG - 1) - 16 * (x[W - 1] - N[W - 1])                           # the top digits with signs turned
    more_signed = c.node(c.t_ge(top, 1, -15, 15), "more_signed")
    below = lambda first: c.t_and([first]) + [t for k in range(DIG - 1) for t in c.t_and(same[k + 1:] + [more[k]])]
    equal, ult, lt = c.and_(same, "equal"), c.node(below(more[DIG - 1]), "ult"), c.node(below(more_signed), "lt")

    def product(A, B, name):
        """Low 64 bits of A times B, in base 4: 32 digits a side.

        Digit products, summed by column (a column's sum is at most 158, so it stays inside eight bits).  Each sum is
        split into base-4 digits and those are summed by column again, twice, which leaves two numbers; they are
        added as the adder adds, every carry at once.  Seven levels, where carrying from column to column would be 32."""
        n4 = W // 2
        hot = lambda bits, tag: [{u: c.and_([lit(bits[2 * k], u & 1), lit(bits[2 * k + 1], u >> 1)], f"{name}.{tag}{k}={u}")
                                  for u in (1, 2, 3)} for k in range(n4)]
        a, b = hot(A, "a"), hot(B, "b")
        pairs = [(u, v) for u in (1, 2, 3) for v in (1, 2, 3)]
        cols = []
        for k in range(n4):
            terms = [t for p in range(k + 1) for u, v in pairs if u * v & 3 for t in c.t_and([a[p][u], b[k - p][v]], u * v & 3)]
            terms += [t for p in range(k) for u, v in pairs if u * v >> 2 for t in c.t_and([a[p][u], b[k - 1 - p][v]], u * v >> 2)]
            cols.append((c.node(terms, f"{name}.col{k}"), 5 * k + 3))
        digits = lambda z, top, tag: [from_bits(bits[j:j + 2]) for bits in [bits_of(z, 0, 0, top, top.bit_length() + top.bit_length() % 2, tag)]
                                      for j in range(0, len(bits), 2)]
        first = [digits(z, top, f"{name}.s{k}") for k, (z, top) in enumerate(cols)]                 # up to four digits a column
        again = [sum((first[k - j][j] for j in range(4) if k - j >= 0 and j < len(first[k - j])), 0 * one) for k in range(n4)]   # at most 12
        second = [digits(z, 12, f"{name}.t{k}") for k, z in enumerate(again)]                      # two digits a column
        u = [second[k][0] + (second[k - 1][1] if k else 0 * one) for k in range(n4)]                # at most 6: two numbers, added
        g = [c.node(c.t_ge(u[k], 4, 0, 6), f"{name}.g{k}") for k in range(n4 - 1)]
        pr = [c.node(c.t_eq(u[k], 3, 0, 6), f"{name}.p{k}") for k in range(n4 - 1)]
        carry = [0 * one] + [c.node([t for j in range(k) for t in c.t_and([g[j]] + pr[j + 1:k])], f"{name}.c{k}") for k in range(1, n4)]
        return [bit for k in range(n4) for bit in bits_of(u[k] + carry[k], 0, 0, 7, 2, f"{name}.d{k}")]

    by = [c.and_(equals(T[:6], s), f"by{s}") for s in range(W)]                       # a shift is by the low six bits of T
    by_op = {asm.OP_IN: x, asm.OP_SWAP: x, asm.OP_TN: x, asm.OP_ADD: total, asm.OP_AND: both,
             asm.OP_OR: [x[k] + N[k] - both[k] for k in range(W)], asm.OP_XOR: [x[k] + N[k] - 2 * both[k] for k in range(W)],
             asm.OP_INV: [one - b for b in x], asm.OP_EQ: [equal] * W, asm.OP_LT: [lt] * W, asm.OP_ULT: [ult] * W,
             asm.OP_LOAD: M, asm.OP_MUL: product(x, N, "mul")}
    res = c.select_bits([(OP(k), bits) for k, bits in by_op.items()]
                        + [(OP(asm.OP_RSHIFT) + [by[s]], x[s:]) for s in range(W)]
                        + [(OP(asm.OP_LSHIFT) + [by[s]], [0] * s + x[:W - s]) for s in range(W)]
                        + [([is_keyq], spec.MASK), ([is_key], key), ([read_sp], sp), ([read_rsp], rsp)], W, "res")

    # --- what the record writes: for each place, when, what, and where -----------
    TO_T = ALU + OUT(asm.OUT_T)
    what = {
        "D-2": [(TO_T + D(-2), res)],
        "D-1": [(TO_T + D(-1), res)] + [(OP(k) + D(d), T) for k in (asm.OP_SWAP, asm.OP_TN) for d in (0, 1)]
               + [(OP(k) + D(-1) + OUT(o), T) for k in (asm.OP_SWAP, asm.OP_TN) for o in others(asm.OUT_T)],
        "D0": [(TO_T + D(0), res), (OP(asm.OP_SWAP) + D(1), N)]
              + [(OP(asm.OP_SWAP) + D(0) + OUT(o), N) for o in others(asm.OUT_T)] + [(LITADD(s), lit_total) for s in range(3)],
        "D+1": [(TO_T + D(1), res), (VARFETCH, M)] + [(LITPUSH(s), lv) for s in range(3)]
               + [(OP(asm.OP_SWAP) + OUT(o) + D(1), N) for o in others(asm.OUT_T)]
               + [([one - swap] + ALU + OUT(o) + D(1), T) for o in others(asm.OUT_T)],
        "RS": [(ALU + OUT(asm.OUT_R), res), (CALL, pc1)] + [(ALU + OUT(o) + RM(1), R) for o in others(asm.OUT_R)],
        "MW": [(ALU + OUT(asm.OUT_MEM), res), (VARSTORE, T)],
        "OUT": [([emit], res[:8])],
        "INP": [([is_key], inp1), (READ + [one - is_key], inp)],
        "SP": [(ALU + D(d) + [one - set_sp], sp_plus[d]) for d in (1, -1, -2)] + [([set_sp], res[:9])]
              + [(LITPUSH(s), sp_plus[1]) for s in range(3)]
              + [(VARFETCH, sp_plus[1]), (VARSTORE, sp_plus[-1]), (JUMP0, sp_plus[-1])],
        "RSP": [(ALU + RM(r) + [one - set_rsp], rsp_plus[r]) for r in (1, -1, -2)] + [([set_rsp], res[:9]), (CALL, rsp_plus[1])],
        "PC": [([i[15]], pc1), (ALU + [n(12)], pc1), (ALU + [i[12]], R[:16]), (JUMP, target), (CALL, target),
               (JUMP0 + [t_zero], target), (JUMP0 + [one - t_zero], pc1)],
    }
    rs_where = c.select_bits([(ALU + OUT(asm.OUT_R) + RM(r), rs_cell[r]) for r in (-2, -1, 0, 1)] + [(CALL, rs_cell[1])]
                             + [(ALU + OUT(o) + RM(1), rs_cell[1]) for o in others(asm.OUT_R)], 10, "rs_where")
    mw_where = c.select_bits([(OP(asm.OP_SWAP) + OUT(asm.OUT_MEM), N[:13]), ([one - swap] + ALU + OUT(asm.OUT_MEM), T[:13]),
                              (VARSTORE, var_cell(i))], 13, "mw_where")
    place = {"D-2": sp_plus[-2], "D-1": sp_plus[-1], "D0": sp_plus[0], "D+1": sp_plus[1], "RS": rs_where, "MW": mw_where,
             "OUT": spec.OUTC - HI, "INP": spec.INP - HI, "SP": spec.SP - HI, "RSP": spec.RSP - HI, "PC": spec.PC - HI}
    val = {s: c.select_bits(cases, W if s in WIDE else 16, f"val.{s}") for s, cases in what.items()}
    present = {s: c.node([t for lits, _ in cases for t in c.t_and(lits)], f"has.{s}") for s, cases in what.items()}
    present["PC"] = one - halt

    # which write the address in hand is: a stack cell by how far it is from the depth, the rest by what they are
    at = {}
    for k, d in enumerate((-2, -1, 0, 1)):
        terms = []
        for s in range(4):
            o = (s + d) % 4
            terms += c.t_and([nk["ds"], lit(nab[0], o & 1), lit(nab[1], o >> 1), lit(sp[0], s & 1), lit(sp[1], s >> 1)])
        at[SLOTS[k]] = c.node(terms, f"at.{SLOTS[k]}")
    at.update({"RS": nk["rs"], "MW": nk["lo"], "OUT": nk["out"], "INP": nk["inp"], "SP": nk["sp"], "RSP": nk["rsp"], "PC": nk["pc"]})

    # a write is over at its fourth value if it is wide, at its first if not; until then the next quarter is said
    over = c.node(c.t_and([qh[3]]) + c.t_and([qh[0], one - wide]), "over")
    nq = [is_addr] + [c.and_([qh[k], wide], f"nq{k + 1}") for k in range(Q - 1)]      # the next token is quarter k of the value
    absent = lambda names: [one - present[s] for s in names]
    nxt = {}
    for k, s in enumerate(SLOTS):
        terms = c.t_and([is_step, one - dead, present[s]] + absent(SLOTS[:k]))
        for j in range(k):
            terms += c.t_and([over, at[SLOTS[j]], present[s]] + absent(SLOTS[j + 1:k]))
        nxt[s] = c.node(terms, f"next.{s}")
    done = c.node([t for k, s in enumerate(SLOTS) for t in c.t_and([over, at[s]] + absent(SLOTS[k + 1:]))], "done")
    stop = c.and_([is_step, dead], "stop")

    # --- the token to say ---------------------------------------------------------
    fam_cases = [([nxt[s]], FAM["ALO"] if s == "MW" else FAM["AHI"]) for s in SLOTS] + [([done], FAM["STEP"]), ([stop], FAM["HALT"])]
    pay_cases = [([nxt[s]], place[s]) for s in SLOTS]
    for s in SLOTS:
        if s in WIDE:
            pay_cases += [([nq[k], at[s]], val[s][16 * k:16 * k + 16]) for k in range(Q)]
        else:
            pay_cases.append(([is_addr, at[s]], val[s]))
    out = c.select_bits(fam_cases, NFAM, "say.fam") + c.select_bits(pay_cases, NPAY, "say.pay")
    last = max(c.level(bit) for bit in out)
    for k, (e, bit) in enumerate(zip(code, out)):
        c.ffn([(-1, one, e), (1, one, -1 * e)], "code.clear", into=e)
        c.ffn([(-KAPPA, one, one), (2 * KAPPA, one, bit)], f"exit.code{k}", into=e, min_level=last)
    c.code_dims = [next(iter(e.terms)) for e in code]
    c.keep = list(c.code_dims)
    return c


def said(c: Circ, tokens: list[int], check: bool = True) -> list[int]:
    """The token the circuit says after each position, by the compiler's own exact evaluator."""
    m = evaluate(c, tokens, check=check)
    word = ((m[:, c.code_dims] > 0).astype(np.int64) << np.arange(NFAM + NPAY)).sum(1)
    return [token_of(int(w) & (1 << NFAM) - 1, int(w) >> NFAM) for w in word]


def said_long(c: Circ, tokens: list[int], check: bool = True, chunk: int = 4096, progress: bool = False) -> list[int]:
    import time
    carry, out, start = {}, [], time.time()
    for lo in range(0, len(tokens), chunk):
        m = evaluate(c, tokens[lo:lo + chunk], check=check, carry=carry)
        word = ((m[:, c.code_dims] > 0).astype(np.int64) << np.arange(NFAM + NPAY)).sum(1)
        out += [token_of(int(w) & (1 << NFAM) - 1, int(w) >> NFAM) for w in word]
        if progress:
            print(f"  {min(lo + chunk, len(tokens)):,} of {len(tokens):,} tokens, {time.time() - start:.0f}s", flush=True)
    return out


def compare(c: Circ, tokens: list[int], check: bool = True, progress: bool = False) -> dict:
    """Every token after the boot record, against what the circuit said before it."""
    got = said(c, tokens, check) if len(tokens) <= 4096 else said_long(c, tokens, check, progress=progress)
    first = tokens.index(spec.STEP)
    wrong = [t for t in range(first, len(tokens) - 1) if got[t] != tokens[t + 1]]
    return {"tokens": len(tokens), "compared": len(tokens) - 1 - first, "wrong": len(wrong), "first_wrong": wrong[:1]}


def pack(instructions: list[int]) -> list[int]:
    """Instructions as cells: four to a cell, the first in its low bits."""
    ins = instructions + [0] * (-len(instructions) % 4)
    return [sum(ins[k + j] << (16 * j) for j in range(4)) for k in range(0, len(ins), 4)]


def kernel_image(path: str = "/work/out/kernel/nuc64.hex") -> list[int]:
    b = bytearray()
    for line in open(path):
        b += int(line, 16).to_bytes(4, "little")
    cells = [int.from_bytes(b[k:k + 8], "little") for k in range(0, len(b), 8)]
    while cells and not cells[-1]:
        cells.pop()
    return cells


def run(image: list[int], keys: bytes = b"", limit: int = 2_000_000):
    """The reference machine's trace, until it halts or wants a key that is not there.  (tokens, what it printed)"""
    from fiw.ref64 import Machine
    m = Machine(image, keys)
    for _ in range(limit):
        if m.halted:
            break
        m.step()
    assert m.halted, "it did not stop"
    return m.tokens, bytes(m.out)


def as_model(c: Circ, device: str = "cuda"):
    """The circuit as a stock Qwen3_5ForCausalLM in bfloat16: token ids are fiw/spec64.py's, the output head is tied.

    The model is about 7 billion numbers.  The compiler writes a layer's weights in 32 bits, and all 29 layers at
    once would not fit in memory, so each layer is taken as it is written, made 16 bits and put on the device.  The
    compiler's own function does the writing, unchanged but for where it puts each tensor."""
    import inspect

    import torch
    import chipformer.q35.emit as E
    from chipformer.q35.tiny import BASE, CODE_GAIN, pick_layout
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
    from transformers.models.qwen3_5 import modeling_qwen3_5 as q
    lay, layers = pick_layout(len(c.dims)), c.n_layers()
    n_vocab = -(-spec.VOCAB_SIZE // 64) * 64
    tc = dict(BASE, hidden_size=lay.hidden, vocab_size=n_vocab, num_hidden_layers=layers + 1,
              layer_types=["linear_attention"] * layers + ["full_attention"], intermediate_size=c.target.intermediate,
              linear_num_key_heads=c.target.key_heads, linear_num_value_heads=c.target.value_heads)
    sd = {}
    source = inspect.getsource(E.emit_layers).replace("out[p + k] = t", "sink(p + k, t)")
    assert "sink(p + k, t)" in source
    space = dict(vars(E), sink=lambda k, t: sd.__setitem__(k, t.to(torch.bfloat16).to(device)))
    exec(source, space)
    space["emit_layers"](c, lay, tc, 0, "model.", None, set(c.keep))
    emb = torch.zeros(n_vocab, lay.hidden)
    emb[:spec.VOCAB_SIZE] = E.embedding_rows(c, lay, list(range(spec.VOCAB_SIZE)), lay.hidden)
    norm = torch.full((lay.hidden,), -1.0)                      # the output head sees only the code
    for d in c.code_dims:
        norm[lay.dim(d)] = CODE_GAIN
    E.check_bf16("final norm", norm)
    sd["model.embed_tokens.weight"], sd["model.norm.weight"] = emb.to(torch.bfloat16).to(device), norm.to(torch.bfloat16).to(device)
    sd["lm_head.weight"] = sd["model.embed_tokens.weight"]
    config = Qwen3_5TextConfig(**tc)
    with torch.device("meta"):
        model = Qwen3_5ForCausalLM(config)
    for k, v in model.state_dict().items():                    # the closing layer the class wants: all zeros, it adds nothing
        if k not in sd:
            assert f"layers.{layers}." in k, k
            sd[k] = torch.zeros(v.shape, dtype=torch.bfloat16, device=device)
    model.load_state_dict(sd, strict=True, assign=True)
    model.model.rotary_emb = q.Qwen3_5TextRotaryEmbedding(config=config).to(device)
    return model.eval()


def model_said(model, tokens: list[int], chunk: int = 1024) -> list[int]:
    """The model's own next token after each position, given the true tokens before it.

    A long trace goes through a piece at a time; the model's own cache carries its running state."""
    import torch
    ids = torch.tensor([tokens], device=next(model.parameters()).device)
    out, cache = [], None
    with torch.no_grad():
        for lo in range(0, len(tokens), chunk):
            got = model.model(input_ids=ids[:, lo:lo + chunk], past_key_values=cache, use_cache=True)
            cache = got.past_key_values
            out += model.lm_head(got.last_hidden_state[0]).argmax(-1).tolist()
    return out


if __name__ == "__main__":
    c = build(SMALL)
    print(c.stats())
