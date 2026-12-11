"""The 64-bit Forth machine in the weights, alone: type Forth at its kernel.  No language model is loaded.

    MEM=40g ./run.sh --gpu python -u -m fiw.repl64            # or ./forth64.sh

As fiw/repl35.py for the 16-bit machine.  A reference copy of the machine runs ahead and the model must say every
token of its trace itself; a token that is not the model's own stops the run.
"""
import argparse
import time

import torch

from fiw import forth64
from fiw import spec64 as spec
from fiw.ref64 import Machine, snapshot_tokens


class Chip:
    """The stock model of the 64-bit machine, run ahead of by the reference machine and checked token by token."""

    def __init__(self, model, keys: bytes = b"\n"):
        self.model, self.device = model, next(model.parameters()).device if model is not None else None
        self.m = Machine(forth64.kernel_image(), keys)
        self.cache, self.next, self.fed, self.checked, self.seconds, self.printed = None, None, 0, 0, 0.0, 0
        self.feed(self.m.tokens, check=False)                   # the boot record is given, not said

    def feed(self, tokens: list[int], check: bool, piece: int = 1024) -> None:
        if self.model is None:
            self.checked += len(tokens) if check else 0
            return
        start = time.time()
        for lo in range(0, len(tokens), piece):
            part = tokens[lo:lo + piece]
            with torch.no_grad():
                out = self.model.model(input_ids=torch.tensor([part], device=self.device), past_key_values=self.cache, use_cache=True)
                said = self.model.lm_head(out.last_hidden_state[0]).argmax(-1).tolist()
            if check:
                wrong = [k for k, (a, b) in enumerate(zip([self.next] + said[:-1], part)) if a != b]
                assert not wrong, f"token {self.fed + wrong[0]}: the model said something else"
                self.checked += len(part)
            self.cache, self.next, self.fed = out.past_key_values, said[-1], self.fed + len(part)
            for layer in self.cache.layers:                     # the last layer is all zeros; it need not remember
                if hasattr(layer, "keys") and layer.keys is not None and layer.keys.shape[2] > 4:
                    layer.keys, layer.values = layer.keys[:, :, -4:], layer.values[:, :, -4:]
        self.seconds += time.time() - start

    def run(self, limit: int = 5_000_000) -> tuple[str, int]:
        """Run until the machine wants a key.  Returns what it printed and how many instructions it took."""
        m, at, steps = self.m, len(self.m.tokens), 0
        while not m.halted and steps < limit:
            m.step()
            steps += 1
        assert m.halted and m.ended, "the machine stopped for something other than a key"
        self.feed(m.tokens[at:], check=True)
        out, self.printed = bytes(m.out[self.printed:]).decode("latin-1"), len(m.out)
        return out, steps

    def type(self, text: bytes) -> None:
        """The host types: the keyboard's cells are written, as a record given to the model."""
        m = self.m
        assert m.halted and 0 < len(text) < spec.TAPE_CELLS and 0 not in text
        writes = [(spec.TAPE + k, ch) for k, ch in enumerate(text)] + [(spec.TAPE + len(text), 0), (spec.INP, 0)]
        record = [t for a, v in writes for t in spec.write_tokens(a, v)] + [spec.STEP]
        for a, v in writes:
            m.cells[a] = v
        m.halted = m.ended = False
        m.tokens += record
        self.feed(record, check=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", action="store_true", help="no model at all: the reference machine only")
    args = ap.parse_args()
    model = None
    if not args.reference:
        t = time.time()
        c = forth64.build()
        model = forth64.as_model(c)
        print(f"the 64-bit machine as a stock model: {sum(p.numel() for p in model.parameters()):,} numbers, {c.n_layers()} layers, "
              f"built in {time.time() - t:.0f}s, {torch.cuda.memory_allocated() / 2**30:.1f} GB on the card", flush=True)
    chip = Chip(model)
    _, steps = chip.run()
    print(f"the kernel has booted: {steps:,} instructions, {chip.checked:,} tokens"
          + (f", every one the model's own, {chip.checked / max(chip.seconds, 1e-9):,.0f} tokens a second" if model is not None else "")
          + ".\nType Forth; an empty line ends.  Try:  100000 dup * .      : sq dup * ;      3000000000 sq .", flush=True)
    while True:
        try:
            line = input("\nforth64> ").rstrip("\n")
        except EOFError:
            break
        if not line.strip():
            break
        if len(line) > 120:
            print("  (a line of up to 120 characters)")
            continue
        before, t0, at = chip.checked, chip.seconds, len(chip.m.tokens)
        try:
            chip.type(line.encode("latin-1", "replace") + b"\n")
            out, steps = chip.run()
        except Exception as e:                                  # outside memory, a stack past its end, or a token that was not the model's
            print(f"  the machine stopped: {e or type(e).__name__}. Start again to go on.")
            break
        tokens, seconds = len(chip.m.tokens) - at, chip.seconds - t0
        shown = out[len(line):] if out.startswith(line) else out
        print(f"{shown.strip() or '(nothing printed)'}\n  [{steps:,} instructions, {tokens:,} tokens, {seconds:.1f}s; "
              + ("every token checked to be the model's own]" if model is not None else "reference machine only]"), flush=True)
