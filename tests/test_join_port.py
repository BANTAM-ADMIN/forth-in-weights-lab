"""The machine's side of the join (fiw/join.py): the serve word, on the reference machine.
Run alone (it needs QwenFX's compiler).  With JOIN_MODEL=1 the stock model is checked token by token."""
import os

import numpy as np
import torch

from fiw import join


def test_serve_gives_hexaforths_arithmetic():
    port = join.machine() if os.environ.get("JOIN_MODEL") else join.Port(None)
    rng = np.random.default_rng(0)
    edge = [0, 1, 2, 255, 256, 32767, 32768, 65535]
    pairs = [(a, b) for a in edge for b in edge] + [tuple(int(v) for v in rng.integers(0, 1 << 16, 2)) for _ in range(40)]
    before = port.chip.checked
    for n, x in pairs:
        want = [int(v) for v in join.alu(torch.tensor(n), torch.tensor(x))]
        got = [port.call(op, n, x) for op in range(join.K)]
        assert got == want, (n, x, got, want)
    calls = len(pairs) * join.K
    print(f"\n{calls} calls, {port.chip.checked - before:,} machine tokens, {(port.chip.checked - before) // calls} a call"
          + (", every one the model's own" if port.chip.model is not None else " (reference only)"))
