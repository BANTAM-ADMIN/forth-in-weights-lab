"""The reference model against hexaforth's vm.c."""
import random

import pytest

from fiw import asm, gen, oracle, spec
from fiw.ref import Machine, OutOfScope, Stopped, Undefined, replay

COMPARED = 0


def run_ref(image, steps):
    m = Machine(image, gen.KEYS)
    for _ in range(steps):
        m.step()
    return m


def compare(cases):
    """Each (image, steps) on both; returns (compared, skipped)."""
    global COMPARED
    truth = oracle.run_many([(image, steps, gen.KEYS) for image, steps in cases])
    done = skipped = 0
    for (image, steps), want in zip(cases, truth):
        try:
            got = run_ref(image, steps).state()
        except Undefined:                       # a stack past an end: vm.c does not define it
            skipped += 1
            continue
        except Stopped:
            assert want.stopped is not None, "the reference stopped and vm.c did not"
            skipped += 1
            continue
        except OutOfScope:                      # a port that is not done: nothing to compare
            skipped += 1
            continue
        assert want.stopped is None, f"vm.c stopped and the reference did not: {image[-8:]}"
        ins = next((image[i] for i in range(len(image) - 1, -1, -1) if image[i]), 0)
        for name in ("pc", "ds", "rs", "out", "mem", "park"):
            assert getattr(got, name) == getattr(want, name), (name, hex(ins), steps)
        done += 1
    COMPARED += done
    return done, skipped


def test_every_in_scope_alu_encoding():
    rng = random.Random(1)
    cases, depths = [], []
    for ins in gen.in_scope_alu():
        for _ in range(3):
            image, steps, d = gen.alu_case(ins, rng)
            cases.append((image, steps))
            depths.append(d)
    assert all(gen.DEPTH_MIN <= x <= gen.DEPTH_MAX for d in depths for x in d)
    done, skipped = compare(cases)
    print(f"ALU encodings: {len(gen.in_scope_alu())}, cases compared: {done}, skipped: {skipped}")
    assert done > 10_000
    assert skipped < 0.05 * len(cases)


def test_literals_variables_branches():
    rng = random.Random(2)
    cases = []
    for origin in (0, 0x1000):
        for _ in range(20):
            ds = [gen._value(rng) for _ in range(6)]
            rs = [gen._addr(rng) for _ in range(6)]
            mem = {spec.VAR_BASE: 0x1234, spec.VAR_BASE + 4095: 0xBEEF}
            instructions = [asm.lit(v, s, a) for v in (0, 1, 0xFFF) for s in (0, 1, 2) for a in (False, True)]
            instructions += [asm.var_fetch(0), asm.var_fetch(4095), asm.var_store(0), asm.var_store(4095)]
            for t in (0x123, 0x1123):                           # the kernel, and this page
                instructions += [asm.jump(t), asm.jump0(t), asm.call(t)]
            for ins in instructions:
                for top in (0, ds[-1] | 1):                     # jump-if-zero taken and not
                    cases.append(gen.build(ins, ds[:-1] + [top], rs, mem, origin)[:2])
    done, skipped = compare(cases)
    print(f"literal, variable and branch cases compared: {done}")
    assert done == len(cases) and skipped == 0


def test_signed_and_edges():
    lt = asm.alu(asm.IN_T, asm.OP_LT, asm.OUT_T, d=-1)
    add = asm.alu(asm.IN_T, asm.OP_ADD, asm.OUT_T, d=-1)
    fetch = asm.alu(asm.IN_MEM, asm.OP_IN, asm.OUT_T)
    pad = [7, 7, 7, 7]
    cases = [gen.build(lt, pad + [0x8000, 0x7FFF], pad, {})[:2],
             gen.build(lt, pad + [0x7FFF, 0x8000], pad, {})[:2],
             gen.build(add, pad + [0xFFFF, 1], pad, {})[:2],
             gen.build(fetch, pad + [0xFFFF], pad, {0xFFFF: 0xCAFE})[:2]]
    done, skipped = compare(cases)
    assert (done, skipped) == (4, 0)
    assert run_ref(*cases[0]).state().ds[-1] == 0xFFFF          # -32768 < 32767
    assert run_ref(*cases[1]).state().ds[-1] == 0
    assert run_ref(*cases[2]).state().ds[-1] == 0
    assert run_ref(*cases[3]).state().ds[-1] == 0xCAFE


def test_out_of_scope_raises():
    # a read of a port that is not the keyboard
    image, steps, _ = gen.build(asm.alu(asm.IN_T, asm.OP_IOREAD, asm.OUT_T), [1, 2, 3, 0xC0], [1, 2, 3, 4], {})
    m = Machine(image)
    with pytest.raises(OutOfScope):
        for _ in range(steps):
            m.step()
    assert m.tokens[-1] == spec.FAULT


def test_replay_roundtrip():
    # count up from -10 to 0, then halt
    loop = asm.push(0xFFF6) + [asm.lit(1, 0, True), asm.alu(asm.IN_T, asm.OP_IN, asm.OUT_T, d=1), asm.jump0(6), asm.jump(2)]
    m = Machine(loop)
    for _ in range(200):
        m.step()
        if m.halted:
            break
    assert m.halted and m.state().ds == [0]
    assert replay(m.tokens) == m.cells


def test_counts():
    print(f"reference cases compared with vm.c: {COMPARED}")
    assert COMPARED > 10_000


def test_multiply_shifts_and_keys():
    """The operations the kernel needs, at values chosen to be awkward."""
    T, N = asm.IN_T, asm.IN_N
    mul = asm.alu(T, asm.OP_MUL, asm.OUT_T, d=-1)
    rsh = asm.alu(N, asm.OP_RSHIFT, asm.OUT_T, d=-1)
    lsh = asm.alu(N, asm.OP_LSHIFT, asm.OUT_T, d=-1)
    key = asm.alu(T, asm.OP_IOREAD, asm.OUT_T)
    pad = [7, 7, 7, 7]
    cases = [gen.build(mul, pad + [a, b], pad, {})[:2]
             for a, b in ((0xFFFF, 0xFFFF), (0x8000, 2), (255, 257), (0, 0x1234), (1, 0xFFFF), (0x1234, 0x5678))]
    cases += [gen.build(op, pad + [0xA5C3, s], pad, {})[:2] for op in (rsh, lsh) for s in (0, 1, 15, 16, 17, 63, 64, 79, 0xFFFF)]
    cases += [gen.build(key, pad + [p], pad, {})[:2] for p in (spec.PORT_KEY, spec.PORT_KEYQ)]
    done, skipped = compare(cases)
    assert (done, skipped) == (len(cases), 0)
    assert run_ref(*cases[0]).state().ds[-1] == 1               # 0xffff * 0xffff, low 16 bits
    assert run_ref(*cases[5]).state().ds[-1] == (0x1234 * 0x5678) & 0xFFFF
    assert run_ref(*cases[-2]).state().ds[-1] == gen.KEYS[0]
    assert run_ref(*cases[-1]).state().ds[-1] == 0xFFFF


def test_input_ended_halts():
    key = asm.alu(asm.IN_T, asm.OP_IOREAD, asm.OUT_T)
    m = Machine(asm.push(spec.PORT_KEY) + [key, key], b"")
    for _ in range(3):
        m.step()
    assert m.halted and m.ended and m.tokens[-1] == spec.HALT


def test_shallow_stacks():
    """Every ALU encoding with 0, 1 and 2 cells on each stack: the park cells under them."""
    rng = random.Random(7)
    cases = []
    for ins in gen.in_scope_alu():
        for depth in (0, 1, 2):
            ds = [gen._value(rng) for _ in range(depth)]
            rs = [gen._value(rng) for _ in range(rng.choice((0, 1, 2)))]
            cases.append(gen.build(ins, ds, rs, {})[:2])
    done, skipped = compare(cases)
    print(f"shallow-stack cases compared: {done}, skipped: {skipped}")
    assert done > 8000


def depth_port_cases():
    """Depths read through their ports, and lowered through them, with every stack movement."""
    cases = []
    for port in (spec.PORT_SP, spec.PORT_RSP):
        for inp in (asm.IN_T, asm.IN_N, asm.IN_R):              # read: IN is the port
            for d in (0, 1):
                ds, rs = [1, 2, 3, 4, 5, 6], [9, 8, 7]
                if inp == asm.IN_T:
                    ds[-1] = port
                elif inp == asm.IN_N:
                    ds[-2] = port
                else:
                    rs[-1] = port
                cases.append(gen.build(asm.alu(inp, asm.OP_IOREAD, asm.OUT_T, d=d), ds, rs, {})[:2])
        for d in (0, 1, -1, -2):                                # write: T is the port, N the new depth
            for r in (0, 1, -1, -2):
                for new in (0, 1, 2):
                    ds, rs = [1, 2, 3, 4, 5, new, port], [9, 8, 7, 6, 5]
                    cases.append(gen.build(asm.alu(asm.IN_N, asm.OP_IN, asm.OUT_IO, d=d, r=r), ds, rs, {})[:2])
    return cases


def test_depth_ports():
    cases = depth_port_cases()
    done, skipped = compare(cases)
    print(f"depth-port cases compared: {done}, skipped: {skipped}")
    assert (done, skipped) == (len(cases), 0)
    assert run_ref(*cases[0]).state().ds[-1] == 6               # six cells, read as found
