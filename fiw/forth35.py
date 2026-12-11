"""16-bit Forth as a circuit in Qwen3.5's own layer types.

    python -m fiw.forth35

The machine's cells live in the running state of Gated DeltaNet heads, one row a cell,
found by a one-hot key made from the address.  Its logic is SwiGLU units.  Nothing here
looks back over the trace, so nothing needs more than the 8 bits of exact whole number
that bfloat16 has.  The circuit is written in QwenFX's compiler (chipformer.q35, MIT,
by Divyansh Agrawal), whose checker confirms every value is exact in bfloat16.

The trace is fiw/spec.py's, unchanged: records of ``ADDR a`` ``VAL v`` ending in ``STEP``.

How one instruction goes:

  - every ``VAL`` token writes its cell's row (the key is the ``ADDR`` token before it);
  - at ``STEP`` the operands are read (PC, depths; then the instruction, T, N, R; then
    one memory cell) and latched in one row;
  - every token of the record that follows is worked out from that latch and from which
    write was last named.

Every instruction is here, with the keyboard and the character port.  Memory is the pages
named in PAGES (128 cells each), which cover what the kernel uses; stacks go to depth 126.
Not here: a fetch and a load in one instruction (the kernel has none), and FAULT.
"""
import os
import sys

import numpy as np

# fiw/vendor holds an older chipformer (the attention compiler).  This module needs QwenFX's, which
# has the Qwen3.5 target, so it goes first; run this module's tests in a process of their own.
for _name in [m for m in sys.modules if m == "chipformer" or m.startswith("chipformer.")]:
    del sys.modules[_name]
sys.path.insert(0, os.environ.get("QWENFX", "/qwenfx"))

from chipformer.q35.ir import Chan, Target, evaluate
from chipformer.q35.prims import Circ, from_bits

from fiw import asm, spec

LAG = (0.0, 1.0, 0.0, 0.0)                      # the token before this one
HI = spec.DS - 1                                # 65,536: the data stack's park cell
assert HI == 1 << 16
FAM = {"VAL": 0, "ALO": 1, "AHI": 2, "STEP": 3, "BOOT": 4, "HALT": 5, "FAULT": 6}
NFAM, NPAY = 3, 16
CODE_AMP, KAPPA = 128, 2.0 ** -20
SLOTS = ["D-2", "D-1", "D0", "D+1", "RS", "MW", "OUT", "INP", "SP", "RSP", "PC"]      # the order a record writes in
# The cells that are kept, by page: where a kernel session reads, writes or runs, with room to grow.
PAGES = ([p * 128 for p in range(16)] + [0x1000 + p * 128 for p in range(16)] + [0x2000 + p * 128 for p in range(4)]
         + [0x3000 + p * 128 for p in range(16)] + [0x4000 + p * 128 for p in range(8)])
SMALL = [0, 128, 0x1000, spec.VAR_BASE]                         # enough for the small programs: quicker to build and check


def code_of(t: int) -> tuple[int, int]:
    """A token as the output head tells it apart: a family and 16 bits."""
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


def build(pages: list[int] = PAGES, value_heads: int = 16) -> Circ:
    c = Circ(Target(key_heads=16, value_heads=value_heads, intermediate=9216))   # Qwen3.5-4B's widths (it has 32 value heads)
    one = c.one
    f = lambda name, fn: c.token_feature(name, fn, full=True)
    lit = lambda b, v: b if v else one - b
    match = lambda bits, value, extra=(): (sum((lit(b, value >> i & 1) for i, b in enumerate(bits)), sum(extra, 0 * one))
                                           - (len(bits) + len(extra) - 1))       # 1 if every bit agrees, else 0 or less
    addr = lambda t: t - spec.ADDR_BASE if spec.is_addr(t) else None
    in_ds = lambda a: a is not None and HI <= a <= HI + spec.STACK_CELLS
    in_rs = lambda a: a is not None and spec.RS - 1 <= a < spec.PC
    low = lambda a: a if a < HI else a - HI

    # --- what a token says ----------------------------------------------------
    is_val, is_addr = f("is_val", lambda t: int(spec.is_val(t))), f("is_addr", lambda t: int(spec.is_addr(t)))
    is_step = f("is_step", lambda t: int(t == spec.STEP))
    vb = [f(f"v{i}", lambda t, i=i: (t - spec.VAL_BASE) >> i & 1 if spec.is_val(t) else 0) for i in range(16)]
    ab = [f(f"a{i}", lambda t, i=i: low(addr(t)) >> i & 1 if spec.is_addr(t) else 0) for i in range(16)]
    a_lo = f("a_lo", lambda t: int(spec.is_addr(t) and addr(t) < HI))
    a_ds, a_rs = f("a_ds", lambda t: int(in_ds(addr(t)))), f("a_rs", lambda t: int(in_rs(addr(t))))
    special = {n: f(f"a_{n}", lambda t, cell=cell: int(addr(t) == cell))
               for n, cell in (("pc", spec.PC), ("sp", spec.SP), ("rsp", spec.RSP), ("out", spec.OUTC), ("inp", spec.INP))}
    in_tape = lambda a: a is not None and spec.TAPE <= a < spec.TAPE + spec.TAPE_CELLS
    a_tape = f("a_tape", lambda t: int(in_tape(addr(t))))
    tb = [f(f"tape{i}", lambda t, i=i: (addr(t) - spec.TAPE) >> i & 1 if in_tape(addr(t)) else 0) for i in range(10)]
    rsb = [f(f"rs{i}", lambda t, i=i: (addr(t) - (spec.RS - 1)) >> i & 1 if in_rs(addr(t)) else 0) for i in range(9)]
    dsb1 = [f(f"ds1{i}", lambda t, i=i: (addr(t) - HI + 1) >> i & 1 if in_ds(addr(t)) else 0) for i in range(9)]
    code = [f(f"code{i}", lambda t, i=i: CODE_AMP * (2 * ((code_of(t)[0] | code_of(t)[1] << NFAM) >> i & 1) - 1))
            for i in range(NFAM + NPAY)]
    value = {2 + i: vb[i] for i in range(16)}                   # a row's data: the VAL token's 16 bits

    # --- registers and the token before ---------------------------------------
    reg = lambda name: c.slot_head(name, {0: Chan(special[name], LAG)}, {0: one}, value, one)
    pc_now, sp_now, rsp_now, inp_now = reg("pc"), reg("sp"), reg("rsp"), reg("inp")
    kinds = [a_lo, a_ds, a_rs, special["pc"], special["sp"], special["rsp"], special["out"], special["inp"], ab[0], ab[1]]
    before = c.slot_head("before", {0: one}, {0: one}, {2 + i: Chan(e, LAG) for i, e in enumerate(kinds)},
                         Chan(one, LAG), gate=is_val)
    named = [k + b for k, b in zip(kinds, before)]              # the address this token names, or the one just before a VAL
    n_lo, n_ds, n_rs, n_pc, n_sp, n_rsp, n_out, n_inp, n_o0, n_o1 = named

    # --- the cells --------------------------------------------------------------
    def stack(name, flag, key_bits, depth_bits):
        keys = {r: Chan(match(key_bits, r, [flag]), LAG) for r in range(128)}
        return c.slot_head(name, keys, {r: match(depth_bits[:9], r) for r in range(128)}, value, one)

    def memory(name, where):
        out = None
        for base in pages:                                      # a head a page; only the page asked for answers
            got = c.slot_head(f"{name}@{base:x}", {r: Chan(match(ab, base + r, [a_lo]), LAG) for r in range(128)},
                              {r: match(where, base + r) for r in range(128)}, value, one)
            out = got if out is None else [x + y for x, y in zip(out, got)]
        return out

    T0 = stack("T", a_ds, ab[:9], sp_now)                       # the cell at depth: the top
    N0 = stack("N", a_ds, dsb1, sp_now)                         # keyed one higher, so the same question finds the cell under it
    R0 = stack("R", a_rs, rsb, rsp_now)
    ins0 = memory("ins", pc_now)
    key0 = None                                                 # the next character on the keyboard tape
    for h in range(spec.TAPE_CELLS // 128):
        got = c.slot_head(f"tape{h}", {r: Chan(match(tb, h * 128 + r, [a_tape]), LAG) for r in range(128)},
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
    var_cell = lambda i: i[:12] + [0, 1, 0, 0]                  # VAR_BASE + the instruction's low 12 bits
    assert spec.VAR_BASE == 1 << 13
    where = c.select_bits([(F0["var"], var_cell(ins0)),
                           (F0["op"](asm.OP_LOAD) + F0["inp"](asm.IN_N), N0),
                           (F0["op"](asm.OP_LOAD) + F0["inp"](asm.IN_T), T0),
                           (F0["op"](asm.OP_LOAD) + F0["inp"](asm.IN_R), R0),
                           (F0["alu"] + F0["inp"](asm.IN_MEM), T0)], 16, "where")
    M0 = memory("mem", where)

    # --- the latch: written at STEP, read by every token of the record ----------
    held = ins0 + T0 + N0 + R0 + M0 + pc_now
    L = c.slot_head("latch", {0: is_step}, {0: one}, {2 + j: e for j, e in enumerate(held)}, one)
    i, T, N, R, M, pc = (L[16 * k:16 * k + 16] for k in range(6))
    L2 = c.slot_head("latch2", {0: is_step}, {0: one},
                     {2 + j: e for j, e in enumerate(sp_now[:8] + rsp_now[:8] + inp_now[:10] + key0)}, one)
    sp, rsp, inp, key = L2[:8], L2[8:16], L2[16:26], L2[26:34]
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

    def adder(A, B, name):
        """16-bit sum, four bits at a time: sums of digits, then the carries, then the digits."""
        s = [from_bits(A[4 * k:4 * k + 4]) + from_bits(B[4 * k:4 * k + 4]) for k in range(4)]
        g = [c.node(c.t_ge(s[k], 16, 0, 30), f"{name}.g{k}") for k in range(3)]
        p = [c.node(c.t_eq(s[k], 15, 0, 30), f"{name}.p{k}") for k in range(3)]
        carry = [0 * one, g[0], c.node(c.t_and([g[1]]) + c.t_and([p[1], g[0]]), f"{name}.c2"),
                 c.node(c.t_and([g[2]]) + c.t_and([p[2], g[1]]) + c.t_and([p[2], p[1], g[0]]), f"{name}.c3")]
        return [b for k in range(4) for b in bits_of(s[k] + carry[k], 0, 0, 31, 4, f"{name}.d{k}")]

    halt = c.and_([n(k) for k in range(16)], "halt")
    t_zero = c.and_([one - b for b in T], "t_zero")
    swap = c.and_(OP(asm.OP_SWAP), "swap")
    x = c.select_bits([(ALU + INP(asm.IN_N), N), (ALU + INP(asm.IN_T), T), (ALU + INP(asm.IN_MEM), M),
                       (ALU + INP(asm.IN_R), R)], 16, "x")
    lv = c.select_bits([([i[15]] + F["shift"](0), i[:12]), ([i[15]] + F["shift"](1), [0] * 12 + i[:4])], 16, "lv")
    num = lambda bits: from_bits(bits)
    sp_plus = {d: sp if d == 0 else bits_of(num(sp), d, 0, 127, 9, f"sp{d:+d}") for d in (-2, -1, 0, 1)}
    rsp_plus = {r: rsp if r == 0 else bits_of(num(rsp), r, 0, 127, 9, f"rsp{r:+d}") for r in (-2, -1, 0, 1)}
    rs_cell = {r: bits_of(num(rsp), 257 + r, 0, 127, 10, f"rs_cell{r:+d}") for r in (-2, -1, 0, 1)}

    def plus_one(bits, name):
        """Each bit turns over when every bit under it is set."""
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
    no_key = c.and_([is_key] + [one - b for b in key], "no_key")                       # the text has all been read
    dead = halt + no_key
    TO_IO = ALU + OUT(asm.OUT_IO)
    to_port = lambda v, name: c.node(c.t_and(OP(asm.OP_SWAP) + OUT(asm.OUT_IO) + equals(N, v))
                                     + c.t_and([one - swap] + TO_IO + equals(T, v)), name)
    emit, set_sp, set_rsp = to_port(spec.PORT_EMIT, "emit"), to_port(spec.PORT_SP, "set_sp"), to_port(spec.PORT_RSP, "set_rsp")

    # --- the arithmetic ---------------------------------------------------------
    both = [c.and_([x[k], N[k]], f"and{k}") for k in range(16)]
    total, lit_total = adder(x, N, "add"), adder(T, lv, "litadd")
    digit = lambda bits, k: from_bits(bits[4 * k:4 * k + 4])
    same = [c.node(c.t_eq(digit(x, k) - digit(N, k), 0, -15, 15), f"same{k}") for k in range(4)]
    more = [c.node(c.t_ge(digit(x, k) - digit(N, k), 1, -15, 15), f"more{k}") for k in range(4)]       # N's digit is the smaller
    top = digit(x, 3) - digit(N, 3) - 16 * (x[15] - N[15])                                           # the top digits with signs turned
    more_signed = c.node(c.t_ge(top, 1, -15, 15), "more_signed")
    below = lambda first: (c.t_and([first]) + c.t_and([same[3], more[2]]) + c.t_and([same[3], same[2], more[1]])
                           + c.t_and([same[3], same[2], same[1], more[0]]))
    equal, ult, lt = c.and_(same, "equal"), c.node(below(more[3]), "ult"), c.node(below(more_signed), "lt")

    def product(A, B, name):
        """Low 16 bits of A times B, a base-16 digit at a time: digit products, then the columns with their carries."""
        hot = lambda bits, tag: [[c.and_([lit(bits[4 * k + j], u >> j & 1) for j in range(4)], f"{name}.{tag}{k}={u}")
                                  for u in range(16)] for k in range(4)]
        a, b = hot(A, "a"), hot(B, "b")
        lo, hi = {}, {}
        for p in range(4):
            for q in range(4 - p):
                pairs = [(u, v) for u in range(1, 16) for v in range(1, 16)]
                lo[p, q] = c.node([t for u, v in pairs for t in c.t_and([a[p][u], b[q][v]], u * v & 15) if u * v & 15], f"{name}.lo{p}{q}")
                hi[p, q] = c.node([t for u, v in pairs for t in c.t_and([a[p][u], b[q][v]], u * v >> 4) if u * v >> 4], f"{name}.hi{p}{q}")
        col = lambda k: sum((lo[p, k - p] for p in range(k + 1)), 0 * one) + sum((hi[p, k - 1 - p] for p in range(k)), 0 * one)
        bits, carry, top = [], 0 * one, [15, 44, 75, 106]
        for k in range(4):
            z = col(k) + carry
            bits += bits_of(z, 0, 0, top[k], 4, f"{name}.d{k}")
            if k < 3:
                carry = c.node([t for m in range(1, top[k] // 16 + 1) for t in c.t_ge(z, 16 * m, 0, top[k])], f"{name}.c{k}")
        return bits

    by = [c.and_(equals(T[:6], s), f"by{s}") for s in range(16)]                      # a shift is by T; 16 or more leaves nothing
    by_op = {asm.OP_IN: x, asm.OP_SWAP: x, asm.OP_TN: x, asm.OP_ADD: total, asm.OP_AND: both,
             asm.OP_OR: [x[k] + N[k] - both[k] for k in range(16)], asm.OP_XOR: [x[k] + N[k] - 2 * both[k] for k in range(16)],
             asm.OP_INV: [one - b for b in x], asm.OP_EQ: [equal] * 16, asm.OP_LT: [lt] * 16, asm.OP_ULT: [ult] * 16,
             asm.OP_LOAD: M, asm.OP_MUL: product(x, N, "mul")}
    res = c.select_bits([(OP(k), bits) for k, bits in by_op.items()]
                        + [(OP(asm.OP_RSHIFT) + [by[s]], x[s:]) for s in range(16)]
                        + [(OP(asm.OP_LSHIFT) + [by[s]], [0] * s + x[:16 - s]) for s in range(16)]
                        + [([is_keyq], 0xFFFF), ([is_key], key), ([read_sp], sp), ([read_rsp], rsp)], 16, "res")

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
        "PC": [([i[15]], pc1), (ALU + [n(12)], pc1), (ALU + [i[12]], R), (JUMP, target), (CALL, target),
               (JUMP0 + [t_zero], target), (JUMP0 + [one - t_zero], pc1)],
    }
    rs_where = c.select_bits([(ALU + OUT(asm.OUT_R) + RM(r), rs_cell[r]) for r in (-2, -1, 0, 1)] + [(CALL, rs_cell[1])]
                             + [(ALU + OUT(o) + RM(1), rs_cell[1]) for o in others(asm.OUT_R)], 10, "rs_where")
    mw_where = c.select_bits([(OP(asm.OP_SWAP) + OUT(asm.OUT_MEM), N), ([one - swap] + ALU + OUT(asm.OUT_MEM), T),
                              (VARSTORE, var_cell(i))], 16, "mw_where")
    place = {"D-2": sp_plus[-2], "D-1": sp_plus[-1], "D0": sp_plus[0], "D+1": sp_plus[1], "RS": rs_where, "MW": mw_where,
             "OUT": spec.OUTC - HI, "INP": spec.INP - HI, "SP": spec.SP - HI, "RSP": spec.RSP - HI, "PC": spec.PC - HI}
    val = {s: c.select_bits(cases, 16, f"val.{s}") for s, cases in what.items()}
    present = {s: c.node([t for lits, _ in cases for t in c.t_and(lits)], f"has.{s}") for s, cases in what.items()}
    present["PC"] = one - halt

    # which write the named address is: a stack cell by how far it is from the depth, the rest by what they are
    at = {}
    for k, d in enumerate((-2, -1, 0, 1)):
        terms = []
        for s in range(4):
            o = (s + d) % 4
            terms += c.t_and([n_ds, lit(n_o0, o & 1), lit(n_o1, o >> 1), lit(sp[0], s & 1), lit(sp[1], s >> 1)])
        at[SLOTS[k]] = c.node(terms, f"at.{SLOTS[k]}")
    at.update({"RS": n_rs, "MW": n_lo, "OUT": n_out, "INP": n_inp, "SP": n_sp, "RSP": n_rsp, "PC": n_pc})

    absent = lambda names: [one - present[s] for s in names]
    nxt = {}
    for k, s in enumerate(SLOTS):
        terms = c.t_and([is_step, one - dead, present[s]] + absent(SLOTS[:k]))
        for j in range(k):
            terms += c.t_and([is_val, at[SLOTS[j]], present[s]] + absent(SLOTS[j + 1:k]))
        nxt[s] = c.node(terms, f"next.{s}")
    done = c.node([t for k, s in enumerate(SLOTS) for t in c.t_and([is_val, at[s]] + absent(SLOTS[k + 1:]))], "done")
    stop = c.and_([is_step, dead], "stop")

    # --- the token to say ---------------------------------------------------------
    fam_cases = [([nxt[s]], FAM["ALO"] if s == "MW" else FAM["AHI"]) for s in SLOTS] + [([done], FAM["STEP"]), ([stop], FAM["HALT"])]
    pay_cases = [([is_addr, at[s]], val[s]) for s in SLOTS] + [([nxt[s]], place[s]) for s in SLOTS]
    out = c.select_bits(fam_cases, NFAM, "say.fam") + c.select_bits(pay_cases, NPAY, "say.pay")
    last = max(c.level(bit) for bit in out)                     # the exit: one sublayer, where the emitter clears the rest
    for k, (e, bit) in enumerate(zip(code, out)):
        c.ffn([(-1, one, e), (1, one, -1 * e)], "code.clear", into=e)
        c.ffn([(-KAPPA, one, one), (2 * KAPPA, one, bit)], f"exit.code{k}", into=e, min_level=last)
    c.code_dims = [next(iter(e.terms)) for e in code]
    c.keep = list(c.code_dims)
    return c


def said(c: Circ, tokens: list[int], check: bool = True) -> list[int]:
    """The token the circuit says after each position, by the compiler's own exact evaluator."""
    m = evaluate(c, tokens, check=check)
    bits = (m[:, c.code_dims] > 0).astype(np.int64)
    word = (bits << np.arange(NFAM + NPAY)).sum(1)
    return [token_of(int(w) & (1 << NFAM) - 1, int(w) >> NFAM) for w in word]


def kernel_image(path: str = "/work/out/kernel/nuc16.hex") -> list[int]:
    """hexaforth's own 16-bit kernel, as fiw/kernel.py reads it (which cannot be imported beside this module)."""
    image: list[int] = []
    for line in open(path):
        v = int(line, 16)
        image += [v & 0xFFFF, v >> 16]
    return image


def session(keys: bytes, limit: int = 2_000_000) -> tuple[list[int], bytes]:
    """The reference machine's trace of the kernel with this typed at it, and what it printed."""
    from fiw.ref import Machine
    m = Machine(kernel_image(), keys)
    for _ in range(limit):
        if m.halted:
            break
        m.step()
    assert m.halted and m.ended, "the kernel did not come back for a key"
    return m.tokens, bytes(m.out)


def run(image: list[int], limit: int = 100_000) -> list[int]:
    """The reference machine's trace of a program, to its halt."""
    from fiw.ref import Machine
    m = Machine(image)
    for _ in range(limit):
        if m.halted:
            break
        m.step()
    assert m.halted, "the program did not halt"
    return m.tokens


def said_long(c: Circ, tokens: list[int], check: bool = True, chunk: int = 8192, progress: bool = False) -> list[int]:
    """`said` for a long trace, a piece at a time: the heads' rows are carried from one piece to the next."""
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
    got = said(c, tokens, check) if len(tokens) <= 8192 else said_long(c, tokens, check, progress=progress)
    first = tokens.index(spec.STEP)                             # the end of the boot record
    wrong = [t for t in range(first, len(tokens) - 1) if got[t] != tokens[t + 1]]
    return {"tokens": len(tokens), "compared": len(tokens) - 1 - first, "wrong": len(wrong), "first_wrong": wrong[:1]}


def as_model(c: Circ):
    """The circuit as a stock Qwen3_5ForCausalLM (bfloat16): token ids are fiw/spec.py's, the output head is tied."""
    import torch
    from chipformer.q35.emit import check_bf16, embedding_rows, emit_layers
    from chipformer.q35.tiny import BASE, CODE_GAIN, pick_layout
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
    lay, layers = pick_layout(len(c.dims)), c.n_layers()
    n_vocab = -(-spec.VOCAB_SIZE // 64) * 64
    tc = dict(BASE, hidden_size=lay.hidden, vocab_size=n_vocab, num_hidden_layers=layers + 1,
              layer_types=["linear_attention"] * layers + ["full_attention"], intermediate_size=c.target.intermediate,
              linear_num_key_heads=c.target.key_heads, linear_num_value_heads=c.target.value_heads)
    sd = emit_layers(c, lay, tc, 0, "model.", None, set(c.keep))
    emb = torch.zeros(n_vocab, lay.hidden)
    emb[:spec.VOCAB_SIZE] = embedding_rows(c, lay, list(range(spec.VOCAB_SIZE)), lay.hidden)
    sd["model.embed_tokens.weight"] = emb
    norm = torch.full((lay.hidden,), -1.0)                      # the output head sees only the code
    for d in c.code_dims:
        norm[lay.dim(d)] = CODE_GAIN
    check_bf16("final norm", norm)
    sd["model.norm.weight"] = norm
    model = Qwen3_5ForCausalLM(Qwen3_5TextConfig(**tc))
    for p in model.parameters():
        p.data.zero_()
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not unexpected and all(k.startswith(f"model.layers.{layers}.") or k == "lm_head.weight" for k in missing)
    model.tie_weights()
    return model.to(torch.bfloat16).eval()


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


def free_run(model, tokens: list[int], limit: int = 20_000) -> list[int]:
    """Given only the boot record, the model writes the rest itself, each token fed back in."""
    import torch
    boot = tokens[:tokens.index(spec.STEP) + 1]
    ids = torch.tensor([boot], device=next(model.parameters()).device)
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=limit, do_sample=False, eos_token_id=spec.HALT, pad_token_id=spec.FAULT)
    return out[0].tolist()


if __name__ == "__main__":
    from fiw.programs import PROGRAMS
    circuit = build(SMALL)
    print(circuit.stats())
    for name, image in PROGRAMS.items():
        print(name, compare(circuit, run(image)))
