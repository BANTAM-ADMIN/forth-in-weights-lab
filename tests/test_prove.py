"""The gate: a word is admitted on a proof by exhaustion, of what the kernel compiled."""
import json
import random

import numpy as np
import pytest

from fiw import asm, gen, kernel, prove
from fiw.prove import Spec
from fiw.ref import Machine, Stopped

T, N, R = asm.IN_T, asm.IN_N, asm.IN_R
# Shorter forms found by the hexaforth-superopt search (results/shorter-forms.txt), which
# tested them on a million states at 64 bits and called that "testing, not proof".
MINUS_ONE = [asm.alu(N, asm.OP_EQ, asm.OUT_T, d=1)]                      # N == N, pushed
ONE_LESS = MINUS_ONE + [asm.alu(T, asm.OP_ADD, asm.OUT_T, d=-1)]
SIGN = [asm.alu(N, asm.OP_XOR, asm.OUT_T, d=1), asm.alu(T, asm.OP_LT, asm.OUT_T)]
SIGN_WRONG = [asm.alu(T, asm.OP_LT, asm.OUT_T, d=1), asm.alu(T, asm.OP_LT, asm.OUT_T)]   # its candidate #7

TYPED = b""": dec 1- ;
: neg1 -1 ;
: sign s>d ;
: sq dup * ;
: cube dup sq * ;
: avg 2dup + 2/ ;
: mx 2dup < if swap then drop ;
"""
NAMES = ["dec", "neg1", "sign", "sq", "cube", "avg", "mx"]
MEANT = {
    "dec": Spec(1, lambda t: [t - 1], "T - 1"),
    "neg1": Spec(0, lambda: [np.uint32(0xFFFF)], "push -1"),
    "sign": Spec(1, lambda t: [t, np.where(t & 0x8000, 0xFFFF, 0)], "T, then -1 if T is negative, else 0"),
    "sq": Spec(1, lambda t: [t * t], "T * T"),
    "cube": Spec(1, lambda t: [t * t * t], "T * T * T"),
}
LEDGER = []


def test_the_array_model_is_the_reference_model():
    """Every pure ALU instruction and some literals, on random states, against fiw/ref.py."""
    rng = random.Random(11)
    pure = [i for i in gen.in_scope_alu() if prove.is_pure(i) and not i >> 12 & 1]
    pure += [asm.lit(v, s, a) for v in (0, 1, 0xFFF) for s in (0, 1) for a in (False, True)]
    to_r = asm.alu(T, asm.OP_IN, asm.OUT_R, d=-1, r=1)          # >r: a return-stack cell of the word's own
    rdrop = asm.alu(T, asm.OP_IN, asm.OUT_T, r=-1)
    compared, covered = 0, set()
    for ins in pure:
        own = asm.MOVE_OF[ins & 3] if not ins & 0x8000 else 0   # what it does to the return stack's depth
        for mine in (0, 1, 2):                                  # alone, and with cells of its own up there
            before = [asm.lit(0x5A5 + mine), to_r] * mine
            left = mine + own
            if left < 0:
                continue
            seq = before + [ins] + [rdrop] * left
            for _ in range(3):
                ds = [gen._value(rng) for _ in range(3)]
                if (ins >> 4 & 15) in (asm.OP_RSHIFT, asm.OP_LSHIFT) and rng.random() < 0.7:
                    ds[-1] = rng.randrange(18)
                try:
                    run = prove.execute(seq, [np.array([v]) for v in ds])
                except prove.Unprovable:
                    continue                                    # reads its return address, or deeper
                image = asm.push(7) + [asm.TO_R] + [i for v in ds for i in asm.push(v)] + seq
                m = Machine(image)
                try:
                    for _ in range(len(image)):
                        m.step()
                except Stopped:
                    continue
                want = m.state().ds
                got = [int(run.D[i][0]) for i in range(run.sp)]
                assert got == want and m.state().rs == [7], (hex(ins), ds, got, want)
                compared += 1
                covered.add(ins)
    print(f"array model against the reference model: {compared} cases, "
          f"{len(covered)} of {len(pure)} pure instructions")
    assert compared > 2000 and len(covered) > 0.75 * len(pure)


def test_shorter_forms_are_proved_at_16_bits():
    for name, short, long in (("-1", MINUS_ONE, asm.push(0) + [asm.alu(T, asm.OP_INV, asm.OUT_T)]),
                              ("1-", ONE_LESS, MEANT["dec"]),
                              ("s>d", SIGN, MEANT["sign"])):
        v = prove.equivalent(short, long)
        print(f"{name} in {len(short)} instruction(s): {v}")
        assert v.proven and v.states == 65536 ** v.inputs


def test_a_wrong_form_is_refuted_with_a_state():
    v = prove.equivalent(SIGN_WRONG, MEANT["sign"])
    print(f"a wrong s>d: {v}")
    assert not v.proven and v.counterexample["first"] != v.counterexample["second"]
    assert not prove.equivalent(ONE_LESS, Spec(1, lambda t: [t + 1])).proven


def test_what_cannot_be_proved_says_so():
    with pytest.raises(prove.Unprovable):
        prove.equivalent([asm.alu(asm.IN_MEM, asm.OP_IN, asm.OUT_T)], MEANT["dec"])     # a fetch
    with pytest.raises(prove.Unprovable):
        prove.equivalent([asm.jump0(5)], MEANT["dec"])
    with pytest.raises(prove.Unprovable):
        prove.equivalent([asm.alu(R, asm.OP_IN, asm.OUT_T, d=1)], MEANT["dec"])         # r@ of its caller


def test_the_gate_on_words_the_kernel_compiled():
    """Type definitions at the real kernel, take what it compiled out of the machine's
    memory, and admit each word only on a proof that it does what it is meant to."""
    image = kernel.load_hex()
    traces, _ = kernel.run(TYPED, image)
    codes = prove.defined(traces[-1].cells, image)
    assert len(codes) == len(NAMES), [[hex(i) for i in c] for c in codes]
    for name, code in zip(NAMES, codes):
        entry = prove.admit(name, code, MEANT[name]) if name in MEANT else \
            {"word": name, "code": [f"{i:04x}" for i in code], "status": "unproved", "why": "nothing to prove it against"}
        LEDGER.append(entry)
        print(f"{name:5} {' '.join(entry['code']):28} {entry['status']}"
              + (f": {entry['states']:,} states" if "states" in entry else f": {entry.get('why', '')}"))
    status = {e["word"]: e["status"] for e in LEDGER}
    assert all(status[w] == "proven" for w in MEANT), status
    assert status["mx"] == "unproved"                           # it branches; nothing here proves that
    with open("/work/out/dictionary.json", "w") as f:
        json.dump(LEDGER, f, indent=1)


def test_the_kernel_compiles_longer_than_need_be():
    """What the kernel compiles for 1- and -1 is longer than the proved shorter forms."""
    assert LEDGER, "run after the gate test"
    code = {e["word"]: e["code"] for e in LEDGER}
    dec, neg1 = len(code["dec"]) - 1, len(code["neg1"]) - 1     # less the exit
    print(f"kernel: 1- is {dec} instructions, -1 is {neg1}; proved forms: {len(ONE_LESS)} and {len(MINUS_ONE)}")
    assert dec > len(ONE_LESS) and neg1 > len(MINUS_ONE)
    assert prove.equivalent([int(c, 16) for c in code["dec"]], ONE_LESS).proven
    assert prove.equivalent([int(c, 16) for c in code["neg1"]], MINUS_ONE).proven
