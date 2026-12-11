"""hexaforth's reference VM as the oracle (oracle/hf16.c wraps the clone's vm.c)."""
import json
import os
import struct
import subprocess
from dataclasses import dataclass, field

BIN = "/tmp/hf16"
MEM_CELLS = 1 << 16


@dataclass
class State:
    pc: int
    ds: list[int]
    rs: list[int]
    mem: list[int] = field(repr=False)
    out: bytes = b""
    halted: bool = False
    stopped: str | None = None
    park: tuple[int, int] = (0, 0)      # the cell under each stack


def _build() -> None:
    if not os.path.exists(BIN):
        subprocess.run(["/work/oracle/build.sh", BIN], check=True)


def run_many(cases: list[tuple]) -> list[State]:
    """The machine after `steps` instructions of each (image, steps[, keys]), run from reset."""
    _build()
    blob = [struct.pack("<I", len(cases))]
    for image, steps, *rest in cases:
        keys = rest[0] if rest else b""
        assert len(image) <= MEM_CELLS
        blob.append(struct.pack(f"<III{len(image)}H", steps, len(image), len(keys), *image) + bytes(keys))
    p = subprocess.run([BIN], input=b"".join(blob), capture_output=True, check=True)
    lines = p.stdout.decode().splitlines()
    assert len(lines) == len(cases), (len(lines), len(cases), p.stderr[-300:])
    out = []
    for (image, *_), line in zip(cases, lines):
        d = json.loads(line)
        if "stopped" in d:
            out.append(State(0, [], [], [], stopped=f"exit {d['stopped']}"))
            continue
        mem = list(image) + [0] * (MEM_CELLS - len(image))
        for a, v in d["mem"]:
            mem[a] = v
        out.append(State(d["pc"], d["ds"], d["rs"], mem, bytes(d["out"]), d["halted"], park=tuple(d["park"])))
    return out


def run(image: list[int], steps: int, keys: bytes = b"") -> State:
    return run_many([(image, steps, keys)])[0]
