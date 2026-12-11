"""The machine's arithmetic as an organ: frozen gated units a model can feed directly.

The same formulas as the ALU in fiw/circuit.py, built with the same circuit
language and compiled the same way, but with nothing around them: no trace,
no instruction, no memory.  Two operands in (IN and N, each a value and its
16 bits), eight results out.

    add  and  or  xor  mul  eq  lt  ult        (N op IN, as the machine has it)

On whole numbers it is hexaforth's arithmetic exactly (tests/test_organ.py).
It is also a continuous function, since every unit is a product of a line and
a ramp: given numbers that are not quite whole it gives back something nearby.
That is what lets training reach through it.
"""
import numpy as np
from chipformer.dsl.graph import FFN, ONE, Expr
from chipformer.dsl.lib import Circuit

BITS = 16
M = 1 << BITS
OPS = ("add", "and", "or", "xor", "mul", "eq", "lt", "ult")
N_IN = 2 * (1 + BITS)           # IN's value and bits, then N's


def _weigh(bits: list[Expr], lo: int = 0) -> Expr:
    return sum((b * (1 << (i + lo)) for i, b in enumerate(bits)), Expr())


def build() -> tuple[Circuit, list[int], dict[str, Expr]]:
    """(the circuit, the lanes its inputs go on, its outputs by name)."""
    c = Circuit()
    lane = lambda name: c.token_feature(name, lambda t: 0)          # an input lane; nothing reads tokens
    x, xb = lane("IN"), [lane(f"IN.b{i}") for i in range(BITS)]
    n, nb = lane("N"), [lane(f"N.b{i}") for i in range(BITS)]
    inputs = [next(iter(e.terms)) for e in [x] + xb + [n] + nb]

    and_v = c.band_bits(xb, nb, "and")
    s = x + n
    add_v = s - M * c.step(s - M, "carry")
    mul_s = c.ffn([(1 << j, _weigh(nb[:BITS - j]), xb[j]) for j in range(BITS)], "mul")
    mul_v = mul_s - M * c.floor_div(mul_s, M, 15, "mul.hi")
    out = {
        "add": add_v, "and": and_v, "or": x + n - and_v, "xor": x + n - 2 * and_v, "mul": mul_v,
        "eq": (M - 1) * c.eq(x, n, "IN==N"),
        "lt": (M - 1) * c.step((x - M * xb[15]) - (n - M * nb[15]) - 1, "N<IN"),
        "ult": (M - 1) * c.step(x - n - 1, "Nu<IN"),
    }
    return c, inputs, out


def _compile(c: Circuit, inputs: list[int], outs: list[Expr]) -> dict:
    """A circuit as weight matrices: layers of gated units, then a read-out row for each output."""
    d = len(c.dims)

    def row(e: Expr) -> np.ndarray:
        r = np.zeros(d)
        for k, v in e.terms.items():
            r[k] = float(v)
        return r

    layers = []
    for level in sorted({n.level for n in c.nodes}):
        units = [(node.out, coef, a, b) for node in c.nodes if isinstance(node, FFN) and node.level == level
                 for coef, a, b in node.terms]
        gate, up, down = np.zeros((len(units), d)), np.zeros((len(units), d)), np.zeros((d, len(units)))
        for u, (dim, coef, a, b) in enumerate(units):
            gate[u], up[u], down[dim, u] = row(b), row(a), float(coef)
        layers.append((gate, up, down))
    return {"width": d, "inputs": inputs, "layers": layers, "read": np.stack([row(e) for e in outs]),
            "units": sum(len(g) for g, _, _ in layers)}


def compile_organ() -> dict:
    """The organ as weight matrices; its eight results in the order of OPS."""
    c, inputs, out = build()
    return _compile(c, inputs, [out[k] for k in OPS])


def compile_adapter() -> dict:
    """A result made into an operand again: a value in, the value and its 16 bits out.

    The machine gets a result's bits by writing it as a token and reading it back.  This is
    the same thing as a fixed circuit: four base-16 digits, top down, then each digit's bits."""
    c = Circuit()
    v = c.token_feature("v", lambda t: 0)
    rest, bits = v, []
    for d in (3, 2, 1):
        q = c.floor_div(rest, 1 << (4 * d), 15, f"digit{d}")
        rest = rest - (1 << (4 * d)) * q
        bits = c.bits(q, 4, f"digit{d}.b") + bits
    bits = c.bits(rest, 4, "digit0.b") + bits
    return _compile(c, [next(iter(v.terms))], [v] + bits)


def apply(organ: dict, feed: np.ndarray) -> np.ndarray:
    """Run a compiled circuit.  The organ: (..., 34) of IN's value and bits then N's, to (..., 8) results."""
    r = np.zeros(feed.shape[:-1] + (organ["width"],))
    r[..., ONE] = 1.0
    r[..., organ["inputs"]] = feed
    for gate, up, down in organ["layers"]:
        r = r + (np.maximum(r @ gate.T, 0.0) * (r @ up.T)) @ down.T
    return r @ organ["read"].T


def bundle(v: np.ndarray) -> np.ndarray:
    """A number as the organ takes it: its value, then its 16 bits (lowest first)."""
    v = np.asarray(v, dtype=np.int64)
    return np.concatenate([v[..., None], (v[..., None] >> np.arange(BITS)) & 1], axis=-1).astype(np.float64)


def truth(op: str, x: np.ndarray, n: np.ndarray) -> np.ndarray:
    """What the machine's ALU gives for N op IN (fiw/ref.py), on arrays."""
    x, n = np.asarray(x, dtype=np.int64), np.asarray(n, dtype=np.int64)
    flag = lambda b: np.where(b, M - 1, 0)
    signed = lambda a: np.where(a & 0x8000, a - M, a)
    return {"add": (x + n) & (M - 1), "and": x & n, "or": x | n, "xor": x ^ n, "mul": (x * n) & (M - 1),
            "eq": flag(x == n), "lt": flag(signed(n) < signed(x)), "ult": flag(n < x)}[op]


def compile_decimal() -> dict:
    """A value below 65,536 to its five decimal digits, highest first.  For saying a result."""
    c = Circuit()
    v = c.token_feature("v", lambda t: 0)
    rest, digits = v, []
    for d in (4, 3, 2, 1):
        q = c.floor_div(rest, 10 ** d, 9 if d < 4 else 6, f"decimal{d}")
        rest = rest - (10 ** d) * q
        digits.append(q)
    return _compile(c, [next(iter(v.terms))], digits + [rest])
