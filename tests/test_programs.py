"""Whole programs: vm.c, the reference model, the circuit and the weights all agree."""
import numpy as np
import pytest

from fiw import asm, build, check, circuit, oracle, spec
from fiw.programs import PROGRAMS
from fiw.ref import Machine

GRAPH = circuit.build()
RESULTS = {}


def run(image, limit=5000):
    m = Machine(image)
    while not m.halted:
        m.step()
        assert len(m.records) < limit
    return m


@pytest.mark.parametrize("name", sorted(PROGRAMS))
def test_program(name):
    image = PROGRAMS[name]
    m = run(image)
    assert m.tokens[-1] == spec.HALT
    want = oracle.run(image, 100_000)
    got = m.state()
    assert want.stopped is None and want.halted
    for field in ("pc", "ds", "rs", "out", "mem"):
        assert getattr(got, field) == getattr(want, field), field
    n, bad = check.check(GRAPH, m)
    assert n > 0 and not bad, [str(b) for b in bad]
    RESULTS[name] = (len(m.records) - 1, n, got)


def test_stated_results():
    assert len(RESULTS) == len(PROGRAMS) == 6
    assert RESULTS["count_up"][2].ds == [0]
    assert RESULTS["sum_1_to_100"][2].ds == [5050]
    assert RESULTS["recursive"][2].ds == [0] and RESULTS["recursive"][2].rs == []
    assert RESULTS["store_and_return"][2].ds == [0xBEEF]
    assert RESULTS["store_and_return"][2].mem[0x2000] == 0xBEEF
    assert RESULTS["hello"][2].out == b"hello"
    assert RESULTS["far_call"][2].ds == [0, 8]


def test_store_and_return_is_one_record():
    m = run(PROGRAMS["store_and_return"])
    records = [r for r in m.records
               if spec.addr_token(spec.MEM + 0x2000) in r]
    assert len(records) == 1
    names = [spec.token_name(t) for t in records[0]]
    # one instruction: the store, both depths, and the return, then STEP
    assert names == ["@0x2000", "=0xbeef", "@sp", "=0x0000", "@rsp", "=0x0000", "@pc", "=0x0005", "STEP"]


def test_weights_run_a_program():
    """The compiled transformer itself, greedy, token by token from the boot record."""
    w, config = build.compile_model()
    for name in ("store_and_return", "hello"):
        m = run(PROGRAMS[name])
        logits, peak = build.forward(w, config, m.tokens)
        first = check.boot_length(m.tokens) - 1
        assert (logits[first:-1].argmax(axis=1) == np.array(m.tokens[first + 1:])).all(), name
        assert peak > 1 - 1e-9


def test_counts():
    instructions = sum(r[0] for r in RESULTS.values())
    positions = sum(r[1] for r in RESULTS.values())
    for name, (ins, n, _) in sorted(RESULTS.items()):
        print(f"{name}: {ins} instructions, {n} token predictions, {n / max(ins, 1):.2f} tokens an instruction")
    print(f"programs: {instructions} instructions, {positions} token predictions compared")
    assert positions > 1000
