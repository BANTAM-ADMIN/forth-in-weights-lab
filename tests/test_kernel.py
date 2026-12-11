"""hexaforth's real 16-bit kernel, typed at: vm.c, the reference model and the circuit agree.

The image is built by hexaforth's own cross-compiler from its own nuc.fs
(kernel/build.sh); nothing in it is ours.  fiw.kernel.session compares the
final machine with vm.c's and the circuit's prediction of every token.
"""
from fiw import circuit, kernel, spec

GRAPH = circuit.build()
SEEN = {}


def typed(name):
    return open(f"/work/kernel/sessions/{name}.txt", "rb").read()


def test_boots_to_a_prompt():
    r = kernel.session(typed("empty"), GRAPH)
    SEEN["empty"] = r
    assert r["out"] == "  ok\r\n"


def test_defines_a_word_and_uses_it():
    r = kernel.session(typed("sq"), GRAPH)
    SEEN["sq"] = r
    assert r["out"] == ": sq dup * ;  ok\r\n5 sq . 25  ok\r\n"
    # the definition was compiled by the kernel, into memory, during the run
    image = kernel.load_hex()
    new = [a for a, (was, now) in enumerate(zip(image, r["machine"].cells[spec.MEM:spec.MEM + spec.MEM_CELLS])) if was != now]
    assert any(a >= 0x4000 for a in new), "nothing was compiled where new code goes"


def test_builds_a_word_on_a_word_it_just_made():
    r = kernel.session(typed("cube"), GRAPH)
    SEEN["cube"] = r
    assert r["out"].endswith("3 cube . 27  ok\r\n")


def test_a_long_session_in_several_traces():
    """Nine lines: a loop, a variable and two recursive words.  More than one trace holds."""
    r = kernel.session(typed("long"), GRAPH)
    SEEN["long"] = r
    assert r["traces"] > 1
    for line in ("sum-cubes . 225  ok", "10 fib . 55  ok", "7 fact . 5040  ok"):
        assert line in r["out"], line


def test_typing_more_when_the_kernel_waits(monkeypatch):
    """The same session with the text given a few characters at a time prints the same."""
    monkeypatch.setattr(kernel, "TYPED_AT_ONCE", 7)
    r = kernel.session(typed("sq"), GRAPH)
    assert r["traces"] >= 3
    assert r["out"] == SEEN["sq"]["out"] and r["instructions"] == SEEN["sq"]["instructions"]


def test_counts():
    assert len(SEEN) == 4
    for name, r in SEEN.items():
        print(f"{name}: {r['instructions']} instructions, {r['traces']} trace(s), {r['tokens']} tokens "
              f"({r['boot_tokens']} of them boot records), {r['predictions']} predictions compared, "
              f"{r['predictions'] / r['instructions']:.2f} tokens an instruction")
    assert sum(r["predictions"] for r in SEEN.values()) > 100_000
