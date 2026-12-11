"""The circuit graph against the reference model's traces."""
import random
from concurrent.futures import ProcessPoolExecutor

import pytest

from fiw import asm, check, circuit, gen, spec
from fiw.ref import Machine, OutOfScope, Stopped

GRAPH = None
COMPARED = 0


def graph():
    global GRAPH
    GRAPH = GRAPH or circuit.build()
    return GRAPH


def trace(image, steps):
    m = Machine(image, gen.KEYS)
    try:
        for _ in range(steps):
            m.step()
    except OutOfScope:
        pass
    return m.tokens


def _one(case):
    image, steps = case
    try:
        tokens = trace(image, steps)
    except Stopped:
        return None
    n, bad = check.check_tokens(graph(), tokens)
    return n, [str(b) for b in bad], hex(image[steps - 1] if steps <= len(image) else 0)


def run_cases(cases):
    global COMPARED
    with ProcessPoolExecutor(8) as pool:
        results = list(pool.map(_one, cases, chunksize=32))
    done = [r for r in results if r is not None]
    bad = [(ins, b) for n, b, ins in done if b]
    assert not bad, bad[:5]
    COMPARED += sum(n for n, _, _ in done)
    return len(done), sum(n for n, _, _ in done)


def test_single_instructions():
    rng = random.Random(3)
    cases = [gen.alu_case(ins, rng, small=True)[:2] for ins in gen.in_scope_alu()]
    cases_done, positions = run_cases(cases)
    print(f"ALU cases checked: {cases_done}, token predictions compared: {positions}")
    assert cases_done > 4000


def test_literals_variables_branches():
    rng = random.Random(4)
    cases = []
    for origin in (0, 0x1000):
        ds = [gen._value(rng) for _ in range(5)]
        rs = [gen._addr(rng) for _ in range(5)]
        mem = {spec.VAR_BASE: 0x1234, spec.VAR_BASE + 4095: 0xBEEF}
        instructions = [asm.lit(v, s, a) for v in (0, 1, 0xFFF) for s in (0, 1, 2) for a in (False, True)]
        instructions += [asm.var_fetch(0), asm.var_fetch(4095), asm.var_store(0), asm.var_store(4095)]
        for t in (0x123, 0x1123):
            instructions += [asm.jump(t), asm.jump0(t), asm.call(t)]
        for ins in instructions:
            for top in (0, ds[-1] | 1):
                cases.append(gen.build(ins, ds[:-1] + [top], rs, mem, origin)[:2])
    cases_done, positions = run_cases(cases)
    print(f"literal, variable and branch cases checked: {cases_done}, predictions: {positions}")
    assert cases_done == len(cases)


def last_prediction(image, steps):
    tokens = trace(image, steps)
    n, bad = check.check_tokens(graph(), tokens)
    assert n > 0 and not bad, bad
    return tokens[-1]


def test_fault_token():
    # a read of a port that is not the keyboard
    image, steps, _ = gen.build(asm.alu(asm.IN_T, asm.OP_IOREAD, asm.OUT_T), [1, 2, 3, 0xC0], [1, 2, 3, 4], {})
    assert last_prediction(image, steps) == spec.FAULT
    # a port that is not the character port
    image, steps, _ = gen.build(asm.alu(asm.IN_N, asm.OP_IN, asm.OUT_IO, d=-2), [1, 2, 3, 0xC0], [1, 2, 3, 4], {})
    assert last_prediction(image, steps) == spec.FAULT


def test_halt_token():
    assert last_prediction(asm.push(5) + [0, asm.lit(7)], 5) == spec.HALT


def test_emit():
    image, steps, _ = gen.build(asm.alu(asm.IN_N, asm.OP_IN, asm.OUT_IO, d=-2), [1, 2, 0x141, spec.PORT_EMIT], [1, 2, 3, 4], {})
    tokens = trace(image, steps)
    n, bad = check.check_tokens(graph(), tokens)
    assert not bad
    i = len(tokens) - 1 - tokens[::-1].index(spec.addr_token(spec.OUTC))
    assert tokens[i + 1] == spec.val_token(0x41)


def test_trace_too_long():
    with pytest.raises(check.TraceTooLong):
        check.check_tokens(graph(), trace(asm.push(5) * 60, 60), max_pos=100)


def test_counts():
    print(f"circuit: token predictions compared with the reference: {COMPARED}")
    assert COMPARED > 4000


def test_checker_catches_a_wrong_trace():
    """A check that cannot fail proves nothing: one changed value must be reported."""
    image, steps, _ = gen.build(asm.alu(asm.IN_T, asm.OP_ADD, asm.OUT_T, d=-1), [1, 2, 3, 4], [1, 2, 3, 4], {})
    tokens = trace(image, steps)
    i = len(tokens) - 1 - tokens[::-1].index(spec.val_token(7))    # the sum, 3 + 4
    tokens[i] = spec.val_token(8)
    n, bad = check.check_tokens(graph(), tokens)
    assert bad and bad[0].want == spec.val_token(8) and bad[0].got == spec.val_token(7)


def test_checker_catches_a_wrong_circuit(monkeypatch):
    """The same for the circuit: with add and and exchanged, it must disagree."""
    monkeypatch.setattr(asm, "OP_ADD", 4)
    monkeypatch.setattr(asm, "OP_AND", 3)
    wrong = circuit.build()
    monkeypatch.undo()
    image, steps, _ = gen.build(asm.alu(asm.IN_T, asm.OP_ADD, asm.OUT_T, d=-1), [1, 2, 3, 4], [1, 2, 3, 4], {})
    n, bad = check.check_tokens(wrong, trace(image, steps))
    assert bad


def test_input_ended_halts():
    key = asm.alu(asm.IN_T, asm.OP_IOREAD, asm.OUT_T)
    m = Machine(asm.push(spec.PORT_KEY) + [key] + asm.push(spec.PORT_KEY) + [key], b"A")
    while not m.halted:
        m.step()
    assert m.ended and m.state().ds == [ord("A"), spec.PORT_KEY]
    n, bad = check.check_tokens(graph(), m.tokens)
    assert n > 0 and not bad, [str(b) for b in bad]
    assert m.tokens[-1] == spec.HALT


def test_depth_ports():
    from tests.test_ref import depth_port_cases
    cases = depth_port_cases()
    done, positions = run_cases(cases)
    print(f"depth-port cases checked: {done}, predictions: {positions}")
    assert done == len(cases)
