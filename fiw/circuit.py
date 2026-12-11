"""16-bit Forth as a circuit graph: the transformer's "program".

Every position runs the same circuit and outputs ``next``, the id of the next
token.  As in qwenputer's CHIP-8 circuit, the work is in two halves:

1. Context, meaningful at a record start (a STEP position): read the program
   counter and the two depths, fetch and decode the instruction, read the top
   cells of the stacks and whatever memory it asks for, and work out every
   write of the record: ten slots, each an address, a value and whether the
   instruction makes it.
2. Micro-step, at every position: copy the context from the latest STEP with
   one head, see which write of the record comes next and whether its ADDR or
   its VAL is being predicted, and pick the output.

A stack is its array: the top of the data stack is cell DS + sp - 1.  Which
slots a record has depends only on the bits of the instruction (fiw/ref.py).
"""
from chipformer.dsl.graph import Expr
from chipformer.dsl.lib import Circuit

from fiw import asm, spec

BITS = 16
N_SLOTS = 10


class HexaforthCircuit(Circuit):
    def __init__(self) -> None:
        super().__init__()
        f = self.token_feature
        self.is_val = f("is_val", lambda t: int(spec.is_val(t)))
        self.is_addr = f("is_addr", lambda t: int(spec.is_addr(t)))
        self.is_step = f("is_step", lambda t: int(t == spec.STEP))
        self.val = f("val", lambda t: t - spec.VAL_BASE if spec.is_val(t) else 0)
        # a value's own bits ride on its token, so nothing has to take a value apart
        self.vbits = [f(f"val.b{i}", lambda t, i=i: (t - spec.VAL_BASE) >> i & 1 if spec.is_val(t) else 0)
                      for i in range(BITS)]
        self.addr = f("addr", lambda t: t - spec.ADDR_BASE if spec.is_addr(t) else 0)
        addr2 = f("addr^2", lambda t: (t - spec.ADDR_BASE) ** 2 if spec.is_addr(t) else 0)
        # at a VAL position: the cell being written (from the ADDR token before it)
        self.wa, self.wa2 = self.prev([self.addr, addr2], "write_addr")

    def read(self, q: "Expr | int", name: str, bits: bool = False):
        """The value of cell q now: its latest write, or 0 if it was never written.

        With bits, returns (value, [16 bits])."""
        q = q if isinstance(q, Expr) else self.one * q
        vals = [self.val] + (self.vbits if bits else [])
        *got, found = self.latest_keyed(q, self.wa, self.wa2, self.is_val, vals,
                                        spec.NUM_CELLS, name)
        out = [self.eqglu(v, found - q, 0, f"{name}.hit{i}") for i, v in enumerate(got)]
        return (out[0], out[1:]) if bits else out[0]

    def clamp(self, x: Expr, name: str) -> Expr:
        """x held to a cell number, for a query that is only meant some of the time."""
        return x - self.relu(x - (spec.NUM_CELLS - 1), name)

    def pattern(self, on: Expr, bits: list[Expr], value: int, name: str) -> Expr:
        """on and (bits == value), bits least significant first."""
        conds = [b if value >> i & 1 else 1 - b for i, b in enumerate(bits)]
        return self.all_of(on, *conds, name=name)


def weigh(bits: list[Expr], lo: int = 0) -> Expr:
    return sum((b * (1 << (i + lo)) for i, b in enumerate(bits)), Expr())


def build() -> HexaforthCircuit:
    c = HexaforthCircuit()
    M = 1 << BITS

    # ------------------------------------------------------------ the state
    pc, pcb = c.read(spec.PC, "PC", bits=True)
    sp = c.read(spec.SP, "SP")
    rsp = c.read(spec.RSP, "RSP")
    ins, ib = c.read(spec.MEM + pc, "ins", bits=True)
    t0, tb = c.read(spec.DS + sp - 1, "T", bits=True)
    n0, nb = c.read(spec.DS + sp - 2, "N", bits=True)
    r0, rb = c.read(spec.RS + rsp - 1, "R", bits=True)
    typed = c.read(spec.INP, "INP")                             # characters read so far
    key = c.read(spec.TAPE + typed, "key")                      # the next one; 0 when there are no more

    # ------------------------------------------------------------ decode
    lit = ib[15]
    not_lit = 1 - lit
    sh0 = c.all_of(lit, 1 - ib[13], 1 - ib[12], name="shift0")
    sh1 = c.all_of(lit, 1 - ib[13], ib[12], name="shift12")
    is_var = c.all_of(lit, ib[13], ib[12], name="var")
    plain = lit - is_var
    lit_push = c.all_of(plain, 1 - ib[14], name="lit.push")
    lit_add = c.all_of(plain, ib[14], name="lit.add")
    vfetch = c.all_of(is_var, 1 - ib[14], name="var.fetch")
    vstore = c.all_of(is_var, ib[14], name="var.store")
    jmp = c.all_of(not_lit, 1 - ib[14], 1 - ib[13], name="jump")
    j0 = c.all_of(not_lit, 1 - ib[14], ib[13], name="jump0")
    call = c.all_of(not_lit, ib[14], 1 - ib[13], name="call")
    alu = c.all_of(not_lit, ib[14], ib[13], name="alu")

    v12 = weigh(ib[:12])
    litval = c.select([(sh0, v12), (sh1, weigh(ib[:4], 12))], "litval")     # a shift of 24 leaves 0
    nxt = pc + 1
    target = v12 + c.gate(weigh(pcb[12:], 12), ib[12], "this_page")         # bit 12: this page

    inp = [c.pattern(alu, ib[10:12], k, f"in{k}") for k in range(4)]
    out = [c.pattern(alu, ib[8:10], k, f"out{k}") for k in range(4)]
    op = [c.pattern(alu, ib[4:8], k, f"op{k}") for k in range(16)]
    d0, dp1, dm2, dm1 = (c.pattern(alu, ib[2:4], k, f"d{k}") for k in range(4))
    r0_, rp1, rm2, rm1 = (c.pattern(alu, ib[0:2], k, f"r{k}") for k in range(4))
    ret = c.all_of(alu, ib[12], name="ret")

    # ------------------------------------------------------------ memory through the ALU
    qa = c.select([(is_var, spec.VAR_BASE + v12), (inp[asm.IN_MEM], t0)], "qa")
    a, ab = c.read(c.clamp(qa, "qa.clamp"), "[T]", bits=True)

    def source(n, t, m, r, name):
        return c.select([(inp[asm.IN_N], n), (inp[asm.IN_T], t), (inp[asm.IN_MEM], m),
                         (inp[asm.IN_R], r)], name)

    x = source(n0, t0, a, r0, "IN")
    xb = [source(nb[i], tb[i], ab[i], rb[i], f"IN.b{i}") for i in range(BITS)]
    qb = c.gate(x, op[asm.OP_LOAD], "qb")
    b, bb = c.read(c.clamp(qb, "qb.clamp"), "[IN]", bits=True)

    # ------------------------------------------------------------ the operations
    and_v = c.band_bits(xb, nb, "and")
    and_lo = c.band_bits(xb[:8], nb[:8], "and.lo")
    s = x + n0
    add_v = s - M * c.step(s - M, "carry")
    x_lo, n_lo = weigh(xb[:8]), weigh(nb[:8])
    s_lo = x_lo + n_lo
    add_lo = s_lo - 256 * c.step(s_lo - 256, "carry.lo")
    eq_f = c.eq(x, n0, "IN==N")
    ult_f = c.step(x - n0 - 1, "Nu<IN")
    slt_f = c.step((x - M * xb[15]) - (n0 - M * nb[15]) - 1, "N<IN")
    # multiply: the low 16 bits of N*IN are those of the sum, over the bits j of IN, of
    # 2^j times the low 16-j bits of N.  That sum is under 2^20.
    mul_s = c.ffn([(1 << j, weigh(nb[:BITS - j]), xb[j]) for j in range(BITS)], "mul")
    mul_v = mul_s - M * c.floor_div(mul_s, M, 15, "mul.hi")
    mul_ls = c.ffn([(1 << j, weigh(nb[:8 - j]), xb[j]) for j in range(8)], "mul.lo")
    mul_lo = mul_ls - 256 * c.floor_div(mul_ls, 256, 7, "mul.lo.hi")
    # shifts are by T's low six bits; 16 or more leaves 0
    shifting = op[asm.OP_RSHIFT] + op[asm.OP_LSHIFT]
    by = [c.pattern(shifting, tb[:6], s, f"by{s}") for s in range(BITS)]
    rsh_v = c.ffn([(1, weigh(xb[s:]), by[s]) for s in range(BITS)], "rshift")
    lsh_v = c.ffn([(1 << s, weigh(xb[:BITS - s]), by[s]) for s in range(BITS)], "lshift")
    rsh_lo = c.ffn([(1, weigh(xb[s:s + 8]), by[s]) for s in range(BITS)], "rshift.lo")
    lsh_lo = c.ffn([(1 << s, weigh(xb[:8 - s]), by[s]) for s in range(8)], "lshift.lo")
    # port reads: IN is the port.  Is a key there (always), and the key itself.
    reading = op[asm.OP_IOREAD]
    key_q = c.all_of(reading, c.eq(x, spec.PORT_KEYQ, "IN==key?"), name="key?")
    key_r = c.all_of(reading, c.eq(x, spec.PORT_KEY, "IN==key"), name="key")
    sp_r = c.all_of(reading, c.eq(x, spec.PORT_SP, "IN==sp"), name="sp?")      # the depths, as found
    rsp_r = c.all_of(reading, c.eq(x, spec.PORT_RSP, "IN==rsp"), name="rsp?")
    sp_lo = sp - 256 * c.eq(sp, 256, "sp==256")
    rsp_lo = rsp - 256 * c.eq(rsp, 256, "rsp==256")
    passes = op[asm.OP_IN] + op[asm.OP_SWAP] + op[asm.OP_TN]
    res = c.select([
        (passes, x), (op[asm.OP_ADD], add_v), (op[asm.OP_AND], and_v),
        (op[asm.OP_OR], x + n0 - and_v), (op[asm.OP_XOR], x + n0 - 2 * and_v),
        (op[asm.OP_INV], (M - 1) - x), (op[asm.OP_EQ], (M - 1) * eq_f),
        (op[asm.OP_LT], (M - 1) * slt_f), (op[asm.OP_ULT], (M - 1) * ult_f),
        (op[asm.OP_LOAD], b), (op[asm.OP_MUL], mul_v), (op[asm.OP_RSHIFT], rsh_v),
        (op[asm.OP_LSHIFT], lsh_v), (key_q, M - 1), (key_r, key), (sp_r, sp), (rsp_r, rsp)], "res")
    res_lo = c.select([                                        # its low byte, for the port
        (passes, x_lo), (op[asm.OP_ADD], add_lo), (op[asm.OP_AND], and_lo),
        (op[asm.OP_OR], x_lo + n_lo - and_lo), (op[asm.OP_XOR], x_lo + n_lo - 2 * and_lo),
        (op[asm.OP_INV], 255 - x_lo), (op[asm.OP_EQ], 255 * eq_f),
        (op[asm.OP_LT], 255 * slt_f), (op[asm.OP_ULT], 255 * ult_f),
        (op[asm.OP_LOAD], weigh(bb[:8])), (op[asm.OP_MUL], mul_lo), (op[asm.OP_RSHIFT], rsh_lo),
        (op[asm.OP_LSHIFT], lsh_lo), (key_q, 255), (key_r, key), (sp_r, sp_lo), (rsp_r, rsp_lo)], "res.lo")

    # T->N and T<>N move T into N while IN passes through
    t1 = t0 + c.gate(n0 - t0, op[asm.OP_SWAP], "T'")
    n1 = n0 + c.gate(t0 - n0, op[asm.OP_SWAP] + op[asm.OP_TN], "N'")

    # ------------------------------------------------------------ what is not done here
    emit = c.all_of(out[asm.OUT_IO], c.eq(t1, spec.PORT_EMIT, "T==emit"), name="emit")
    set_sp = c.all_of(out[asm.OUT_IO], c.eq(t1, spec.PORT_SP, "T==sp"), name="set.sp")     # a depth, written
    set_rsp = c.all_of(out[asm.OUT_IO], c.eq(t1, spec.PORT_RSP, "T==rsp"), name="set.rsp")
    bad_port = out[asm.OUT_IO] - emit - set_sp - set_rsp
    bad_read = reading - key_q - key_r - sp_r - rsp_r
    fault = c.step(bad_read + bad_port - 1, "fault")
    # a zero instruction halts; so does asking for a key when the text has all been read
    halt = c.eq(ins, 0, "halt") + c.all_of(key_r, c.eq(key, 0, "key==0"), name="input.ended")

    # ------------------------------------------------------------ depths and where to go
    sp2 = sp + dp1 - dm1 - 2 * dm2 + lit_push + vfetch - vstore - j0
    has_sp = dp1 + dm1 + dm2 + lit_push + vfetch + vstore + j0
    rsp2 = rsp + rp1 - rm1 - 2 * rm2 + call
    has_rsp = rp1 + rm1 + rm2 + call
    taken = c.all_of(j0, c.eq(t0, 0, "T==0"), name="taken")
    new_pc = nxt + c.select([(jmp + call + taken, target - nxt), (ret, r0 - nxt)], "new_pc")

    # ------------------------------------------------------------ the record's writes
    out_t, out_r, out_mem, out_io = out[asm.OUT_T], out[asm.OUT_R], out[asm.OUT_MEM], out[asm.OUT_IO]
    moved = op[asm.OP_SWAP] + op[asm.OP_TN]
    top_m1 = c.all_of(dm1, out_t, name="d-1.T")                 # the result lands on the cell N was in
    top_0 = c.all_of(d0, out_t, name="d0.T")                    # ... or on the cell T was in
    dup_t = c.all_of(dp1, 1 - out_t, name="d+1.keep")
    dup_r = c.all_of(rp1, 1 - out_r, name="r+1.keep")
    lsum = t0 + litval
    lit_sum = lsum - M * c.step(lsum - M, "lit.carry")

    slots: list[tuple[Expr | int, Expr | int, Expr | int]] = [
        (spec.DS + sp - 2, n1, c.all_of(moved, 1 - dm2, 1 - top_m1, name="has.N")),
        (spec.DS + sp - 1, t1, c.all_of(op[asm.OP_SWAP], d0 + dp1, 1 - top_0, name="has.T")),
        (spec.DS + sp2 - 1,
         c.select([(out_t, res), (dup_t, t1), (lit_push, litval), (lit_add, lit_sum), (vfetch, a)], "top.val"),
         out_t + dup_t + lit_push + lit_add + vfetch),
        (spec.RS + rsp2 - 1,
         c.select([(out_r, res), (dup_r, r0), (call, nxt)], "rtop.val"),
         out_r + dup_r + call),
        (c.select([(out_mem, t1), (vstore, spec.VAR_BASE + v12)], "mem.addr"),
         c.select([(out_mem, res), (vstore, t0)], "mem.val"),
         out_mem + vstore),
        (spec.OUTC, res_lo, emit),
        (spec.INP, typed + key_r, reading),
        # a depth written through its port is the depth, after the instruction's own movement
        (spec.SP, sp2 + c.gate(res - sp2, set_sp, "sp.set"), has_sp + c.all_of(set_sp, d0, name="sp.set.only")),
        (spec.RSP, rsp2 + c.gate(res - rsp2, set_rsp, "rsp.set"), has_rsp + c.all_of(set_rsp, r0_, name="rsp.set.only")),
        (spec.PC, new_pc, c.one),
    ]
    assert len(slots) == N_SLOTS
    ctx: dict[str, Expr] = {"halt": halt, "fault": fault}
    rank = Expr()
    for i, (addr, value, has) in enumerate(slots):
        ctx[f"A{i}"], ctx[f"W{i}"], ctx[f"has{i}"], ctx[f"rank{i}"] = (
            c.one * addr if isinstance(addr, int) else addr,
            c.one * value if isinstance(value, int) else value, has, rank)
        rank = rank + has
    ctx["nw"] = rank
    k = dict(zip(ctx, c.latest(c.is_step, list(ctx.values()), "ctx")))

    # ------------------------------------------------------------ micro-step
    (p0,) = c.latest(c.is_step, [c.pos], "rec_start")
    j = (c.pos - p0 - c.is_addr) / 2                            # which write of the record is next
    at_val, at_addr = c.is_addr, 1 - c.is_addr
    run = 1 - k["halt"] - k["fault"]
    cases: list[tuple[Expr, Expr | int]] = []
    for i in range(N_SLOTS):
        mine = c.eqglu(k[f"has{i}"], j - k[f"rank{i}"], 0, f"slot{i}")
        cases.append((c.all_of(mine, at_val, run, name=f"slot{i}.val"), k[f"W{i}"]))
        cases.append((c.all_of(mine, at_addr, run, name=f"slot{i}.addr"), spec.ADDR_BASE + k[f"A{i}"]))
    cases.append((c.all_of(at_addr, c.eq(j - k["nw"], 0, "j==nw"), run, name="end"), spec.STEP))
    cases.append((c.all_of(c.is_step, k["halt"], name="halts"), spec.HALT))
    cases.append((c.all_of(c.is_step, k["fault"], name="faults"), spec.FAULT))
    c.output("next", c.select(cases, "next"))
    return c
