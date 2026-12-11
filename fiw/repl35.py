"""The Forth machine in the weights, alone: type Forth at its kernel.  No language model is loaded.

    MEM=24g ./run.sh --gpu python -u -m fiw.repl35            # or ./forth.sh
    MEM=24g ./run.sh --gpu python -u -m fiw.repl35 --alone    # the model writes every token itself (slow)

Each line you type is written into the machine's keyboard cells, and the kernel reads, compiles or runs it.
What it prints comes back, with how many instructions and tokens it took.

Checked (the default): a reference copy of the machine runs ahead and the model must say every token of its
trace itself; a token that is not the model's own stops the run.  Alone: nothing runs ahead; the model writes
the trace token by token, and the reference is used only afterwards, to say whether every token was right.
"""
import argparse
import sys
import time

import torch

from fiw import agent35, forth35, spec


def alone(chip, text: bytes, limit: int = 400_000) -> tuple[str, int, int, bool, float]:
    """Type `text`; the model writes the trace by itself until the machine wants a key again."""
    m, model = chip.m, chip.model
    chip.type(text)                                             # the keyboard cells, as a record given to the model
    first, steps = len(m.tokens), 0
    while not m.halted and steps < limit:                       # the reference: only for how long the trace is, and to compare after
        m.step()
        steps += 1
    want = m.tokens[first:]
    start, got, nxt, cache = time.time(), [], chip.next, chip.cache
    with torch.no_grad():
        for _ in range(len(want)):
            got.append(nxt)
            out = model.model(input_ids=torch.tensor([[nxt]], device=chip.device), past_key_values=cache, use_cache=True)
            nxt, cache = int(model.lm_head(out.last_hidden_state[0, -1]).argmax(-1)), out.past_key_values
            for layer in cache.layers:
                if hasattr(layer, "keys") and layer.keys is not None and layer.keys.shape[2] > 4:
                    layer.keys, layer.values = layer.keys[:, :, -4:], layer.values[:, :, -4:]
    chip.cache, chip.next, chip.fed = cache, nxt, chip.fed + len(want)
    printed, chip.printed = bytes(m.out[chip.printed:]).decode("latin-1"), len(m.out)
    return printed, steps, len(want), got == want, time.time() - start


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--alone", action="store_true", help="the model writes every token itself; about 65 tokens a second")
    ap.add_argument("--reference", action="store_true", help="no model at all: the reference machine only")
    args = ap.parse_args()
    model = None
    if not args.reference:
        t = time.time()
        model = forth35.as_model(forth35.build()).to("cuda" if torch.cuda.is_available() else "cpu")
        print(f"the machine as a stock model: {sum(p.numel() for p in model.parameters()):,} numbers, built in {time.time() - t:.0f}s", flush=True)
    chip = agent35.Chip(model)
    chip.run()
    print(f"the kernel has booted ({chip.fed:,} tokens). Type Forth; an empty line ends.\n"
          "Try:  3 4 + .      : sq dup * ;      7 sq .      words", flush=True)
    while True:
        try:
            line = input("\nforth> ").rstrip("\n")
        except EOFError:
            break
        if not line.strip():
            break
        if len(line) > 120:
            print("  (a line of up to 120 characters)")
            continue
        try:
            if args.alone and model is not None:
                out, steps, tokens, right, seconds = alone(chip, line.encode("latin-1", "replace") + b"\n")
                note = f"written by the model alone; every token right: {'yes' if right else 'NO'}"
            else:
                before, t0, at = chip.checked, chip.seconds, len(chip.m.tokens)
                chip.type(line.encode("latin-1", "replace") + b"\n")
                steps0 = getattr(chip.m, "steps", None)
                out = chip.run(limit=3_000_000)
                tokens, seconds = len(chip.m.tokens) - at, chip.seconds - t0
                steps = sum(1 for t in chip.m.tokens[at:] if t == spec.STEP)
                note = "every token checked to be the model's own" if model is not None else "reference machine only"
        except (AssertionError, Exception) as e:                # below the stack, outside memory, or a token that was not the model's
            print(f"  the machine stopped: {e or type(e).__name__}. Start again to go on.")
            break
        shown = out[len(line):] if out.startswith(line) else out
        print(f"{shown.strip() or '(nothing printed)'}\n  [{steps:,} instructions, {tokens:,} tokens, {seconds:.1f}s; {note}]", flush=True)
