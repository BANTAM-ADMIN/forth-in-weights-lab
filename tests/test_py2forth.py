"""A small Python compiled to Forth: the kernel, running what comes out, prints what Python would."""
import os

import pytest

from fiw import kernel
from fiw.llmloop import last_number
from fiw.py2forth import Unsupported, compile_python

IMAGE = kernel.load_hex()


def on_the_kernel(source: str) -> int | None:
    traces, _ = kernel.run(compile_python(source).encode(), IMAGE, limit=5_000_000)
    out = b"".join(bytes(m.out) for m in traces).decode("latin-1")
    assert "error:" not in out, out
    return last_number(out)


@pytest.mark.parametrize("name,want", [("features", 5193), ("fib", 17711), ("gcd", 453), ("modpow", 353),
                                       ("triangular", 19900)])
def test_programs(name, want):
    """features.py has recursion, a list, a global, break, continue, a conditional expression and the built-ins."""
    assert on_the_kernel(open(f"/work/kernel/tasks_py/{name}.py").read()) == want


def test_what_it_does_not_take_is_said():
    for source, word in (("import math\nprint(1)", "Import"), ("print(7 / 2)", "Div"),
                         ("x = [k for k in range(3)]\nprint(1)", "ListComp"),
                         ("def f():\n    return g()\ndef g():\n    return f()\nprint(f())", "call each other"),
                         ("print(1 < 2 < 3)", "comparison"), ("print(undefined_thing)", "before anything")):
        with pytest.raises(Unsupported) as e:
            compile_python(source)
        assert word in str(e.value), (source, str(e.value))


def test_lines_fit_the_kernel():
    """The kernel's input line is short; what is typed at it is kept shorter."""
    forth = compile_python(open("/work/kernel/tasks_py/features.py").read())
    assert max(len(line) for line in forth.split("\n")) <= 70
    assert os.path.exists("/work/out/kernel/nuc16.hex")


def test_an_index_outside_a_list_is_an_error_and_not_a_crash():
    source = "a = [0] * 5\na[2] = 7\nprint(a[2])\nk = 200\na[k * k] = 1\nprint(3)\n"
    traces, _ = kernel.run(compile_python(source).encode(), IMAGE, limit=5_000_000)
    out = b"".join(bytes(m.out) for m in traces).decode("latin-1")
    assert "7 -25536 error: -99" in out, out                    # 40,000 wrapped, said, and the run ended
