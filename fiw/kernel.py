"""hexaforth's own 16-bit kernel, run with a text typed at it.

    python -m fiw.kernel kernel/sessions/sq.txt

The image is the real nucleus, built by hexaforth's own cross-compiler
(kernel/build.sh).  The text is typed at its prompt; the run ends when the
kernel asks for a key and there are none left.  Three things are then
compared: vm.c, the reference model, and the circuit's prediction of every
token of the trace.

A trace has a longest length (the lookups compare positions exactly only so
far), so a long run is several traces.  When one is nearly full, or the
kernel is waiting for a key and there is more to type, the next trace starts
from a boot record that is the machine as the last trace left it
(ref.Machine.resume).  That record is worked out from the trace alone.
"""
import os
import subprocess
import sys
import time

from fiw import check, circuit, oracle, spec
from fiw.ref import Machine, replay

HEX = "/work/out/kernel/nuc16.hex"
BUDGET = 200_000            # tokens in a trace before the next is started
TYPED_AT_ONCE = 1000        # characters put on the keyboard tape at a time


def load_hex(path: str = HEX) -> list[int]:
    """The image: each line is 32 bits, two cells, the low one first (main.c of the clone)."""
    if not os.path.exists(path):
        subprocess.run(["sh", "/work/kernel/build.sh"], check=True, capture_output=True)
    image: list[int] = []
    for line in open(path):
        v = int(line, 16)
        image += [v & 0xFFFF, v >> 16]
    assert len(image) == spec.MEM_CELLS, len(image)
    return image


def pieces(keys: bytes, size: int | None = None) -> list[bytes]:
    """The text in pieces that fit the tape, each ending at the end of a line where it can."""
    size = size or TYPED_AT_ONCE
    out = []
    while len(keys) > size:
        cut = keys.rfind(b"\n", 0, size) + 1 or size
        out.append(keys[:cut])
        keys = keys[cut:]
    return out + [keys]


def run(keys: bytes, image: list[int] | None = None, budget: int = BUDGET,
        limit: int = 5_000_000) -> tuple[list[Machine], int]:
    """(the traces, instructions run).  The last trace ends in HALT: a key asked for, none left."""
    typed = pieces(keys)
    m = Machine(image or load_hex(), typed.pop(0))
    traces, instructions = [m], 0
    while True:
        m.step()
        if not m.halted:
            instructions += 1
            assert instructions < limit, "the session did not end"
            if len(m.tokens) >= budget:                         # nearly full: go on in a new trace
                m = Machine.resume(m)
                traces.append(m)
            continue
        assert m.ended, "the kernel halted before asking for a key"
        if not typed:
            return traces, instructions
        m = Machine.resume(m, typed.pop(0))                     # waiting for a key: type some more
        traces.append(m)


def session(keys: bytes, graph=None, budget: int = BUDGET) -> dict:
    """Run the text on all three and compare; returns what was measured."""
    image = load_hex()
    traces, instructions = run(keys, image, budget)
    last = traces[-1]
    want = oracle.run(image, instructions, keys)
    got = last.state()
    assert want.stopped is None
    out = b"".join(bytes(m.out) for m in traces)
    for name in ("pc", "ds", "rs", "mem", "park"):
        assert getattr(got, name) == getattr(want, name), f"the reference and vm.c differ in {name}"
    assert out == want.out, "the reference and vm.c differ in what was printed"
    # every trace after the first starts as the one before it ended, by its tokens alone
    for a, b in zip(traces, traces[1:]):
        assert all(x == y for i, (x, y) in enumerate(zip(replay(a.tokens), replay(b.tokens[:check.boot_length(b.tokens)])))
                   if not spec.INP <= i < spec.NUM_CELLS and i != spec.OUTC)
    graph = graph or circuit.build()
    t0, predictions = time.time(), 0
    for m in traces:
        n, bad = check.check(graph, m)
        assert n > 0 and not bad, [str(b) for b in bad]
        predictions += n
    return {"instructions": instructions, "traces": len(traces),
            "tokens": sum(len(m.tokens) for m in traces),
            "boot_tokens": sum(check.boot_length(m.tokens) for m in traces),
            "predictions": predictions, "seconds": round(time.time() - t0, 1),
            "out": out.decode("latin-1"), "ds": got.ds, "machine": last}


if __name__ == "__main__":
    r = session(open(sys.argv[1], "rb").read())
    r.pop("machine")
    for k, v in r.items():
        print(f"{k}: {v!r}")
