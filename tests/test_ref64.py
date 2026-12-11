"""The 64-bit reference machine (fiw/ref64.py) against hexaforth's own vm.c, on its real 64-bit kernel.
Needs out/kernel/nuc64.hex and out/kernel/vm64 (kernel/build64.sh)."""
import subprocess

import pytest

from fiw import ref64, spec64

SESSIONS = [b"\n", b": sq dup * ;\n7 sq .\n100000 sq .\n", b"3000000000 2 * .\n-5 3 + .\n1 40 lshift .\n", b"hex ffffffffffffffff 1 + .\ndecimal 12345678901234 1000 u/mod . .\n",
            b": fib dup 2 < if exit then dup 1- recurse swap 2 - recurse + ;\n20 fib .\n", b"1 2 3 rot . . .\n9 8 < . 8 9 < . 8 9 u< .\nnosuchword\n"]


def image(path="/work/out/kernel/nuc64.hex"):
    b = bytearray()
    for line in open(path):
        b += int(line, 16).to_bytes(4, "little")
    cells = [int.from_bytes(b[i:i + 8], "little") for i in range(0, len(b), 8)]
    while cells and not cells[-1]:
        cells.pop()
    return cells


@pytest.mark.parametrize("keys", SESSIONS)
def test_the_reference_prints_what_hexaforths_own_machine_prints(keys):
    try:                                                        # vm.c waits for another key when the text ends: stop it there
        theirs = subprocess.run(["stdbuf", "-o0", "/work/out/kernel/vm64", "/work/out/kernel/nuc64.hex"], input=keys, capture_output=True, timeout=5).stdout
    except subprocess.TimeoutExpired as e:
        theirs = e.output or b""
    theirs = theirs.split(b")\n", 1)[1]                         # after its two lines about loading the image
    m = ref64.Machine(image(), keys)
    for _ in range(20_000_000):
        if m.halted:
            break
        m.step()
    assert m.halted and m.ended
    print(bytes(m.out), len(m.records), "instructions")
    assert bytes(m.out) == theirs[:len(m.out)] and len(m.out) > 3, (bytes(m.out), theirs[:len(m.out) + 20])


def test_a_write_is_an_address_then_the_value_sixteen_bits_at_a_time():
    assert len(spec64.write_tokens(spec64.MEM + 5, 0x0123456789ABCDEF)) == 5 and len(spec64.write_tokens(spec64.PC, 0x1234)) == 2
    got = spec64.write_tokens(spec64.DS, 0x0123456789ABCDEF)
    assert [t - spec64.VAL_BASE for t in got[1:]] == [0xCDEF, 0x89AB, 0x4567, 0x0123]
