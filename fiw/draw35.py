"""A picture drawn by a Forth program running on the machine in the weights.

    MEM=24g ./run.sh --gpu python -u -m fiw.draw35            # watch it in the terminal, and record it
    ./draw.sh

The program is a Mandelbrot set in 16-bit fixed point (64 to the unit), eight short Forth words typed at
hexaforth's kernel and compiled by it inside the stock Qwen3.5 model of fiw/forth35.py.  It has no display
to write to: each point's count goes out through the character port, one value a pixel, row by row, and the
picture is those values.  As everywhere here, the reference machine proposes each stretch of trace and the
model is checked to say every token of it itself; a token that is not the model's own stops the run.

The run is recorded (out/draw/replay.json): for each pixel, the instruction and token it arrived at, the
model's time so far, and the last records of the trace before it.
"""
import argparse
import collections
import hashlib
import json
import os
import sys
import time

from fiw import agent35, forth35, spec

OUT = "/work/out/draw"
WIDE, HIGH, MOST = 64, 32, 16
WORDS = (b"variable cx variable cy variable zr variable zi variable n variable px variable py\n"
         b": sq dup * 6 rshift ;\n"
         b": h* * dup 0< if negate 5 rshift negate else 5 rshift then ;\n"
         b": out? zr @ abs 128 > zi @ abs 128 > or dup if exit then drop zr @ sq zi @ sq + 256 > ;\n"
         b": step zr @ sq zi @ sq - cx @ + zr @ zi @ h* cy @ + zi ! zr ! ;\n"
         b": point 0 zr ! 0 zi ! 0 n ! begin step 1 n +! out? n @ 15 > or until n @ ;\n"
         b": row -128 cx ! 0 px ! begin point 48 + emit 3 cx +! 1 px +! px @ 63 > until ;\n"
         b": frame -80 cy ! 0 py ! begin row cr 5 cy +! 1 py +! py @ 31 > until ;\n")
SHADE = [16, 17, 18, 19, 20, 26, 32, 38, 44, 50, 49, 48, 82, 118, 190, 226, 16]      # terminal colours for counts 0..16


def machine(model, show=print):
    name = f"{OUT}/cells-{hashlib.sha1(WORDS).hexdigest()[:12]}.json"
    if os.path.exists(name):
        chip = agent35.Chip(model, cells=json.load(open(name)))
        show(f"the machine, as the kernel left it after compiling the words: boot record of {chip.fed:,} tokens")
        return chip, 0
    chip = agent35.Chip(model)
    chip.run()
    for line in WORDS.splitlines(keepends=True):
        chip.type(line)
        out = chip.run()
        assert out.rstrip().endswith("ok") and "error" not in out, out
    show(f"the eight words typed at the kernel and compiled by it: {chip.checked:,} tokens"
         + (", every one the model's own" if model is not None else " (reference machine only)"))
    if model is not None:
        os.makedirs(OUT, exist_ok=True)
        json.dump(chip.m.cells, open(name, "w"))
    return chip, chip.checked


def screen(pixels, recent, tokens, instructions, seconds, checked):
    rows = ["\x1b[H\x1b[1mA Forth program drawing, on the machine in a model's weights\x1b[0m",
            f"instructions {instructions:>10,}   tokens {tokens:>11,}   every one checked to be the model's own: {'yes' if checked else 'reference only'}"
            f"   {tokens / max(seconds, 1e-9):>6,.0f} tokens a second\x1b[K", "\x1b[2mthe machine's trace (one line an instruction: each cell it changed, then STEP)\x1b[0m"]
    rows += [f"\x1b[38;5;245m{r[:118]}\x1b[0m\x1b[K" for r in recent] + ["\x1b[K"] * (8 - len(recent)) + [""]
    grid = pixels + [None] * (WIDE * HIGH - len(pixels))
    colour = lambda p: 236 if p is None else SHADE[p]
    for y in range(0, HIGH, 2):
        rows.append("".join(f"\x1b[38;5;{colour(grid[y * WIDE + x])};48;5;{colour(grid[(y + 1) * WIDE + x])}m▀" for x in range(WIDE)) + "\x1b[0m")
    rows.append(f"\x1b[K{len(pixels):,} of {WIDE * HIGH:,} points")
    sys.stdout.write("\n".join(rows) + "\n")
    sys.stdout.flush()


def draw(chip, watch: bool = True, piece: int = 4096) -> dict:
    m = chip.m
    chip.type(b"frame\n")
    first, t0, c0 = len(m.tokens), chip.seconds, chip.checked
    instructions, seen, pixels, record, recent = 0, len(m.out), [], [], collections.deque(maxlen=8)
    since, early = 0, []                                        # a glimpse of each point's own sums: instructions 95 to 100 after the last point, where its own numbers are
    if watch:
        sys.stdout.write("\x1b[2J")
    while not m.halted:
        start = len(m.tokens)
        fresh = []
        while not m.halted and len(m.tokens) - start < piece:
            at = len(m.tokens)
            m.step()
            instructions += 1
            recent.append(" ".join(spec.token_name(t) for t in m.tokens[at:]))
            since += 1
            if since == 100:
                early = list(recent)[-6:]
            if len(m.out) > seen:
                for b in m.out[seen:]:
                    if 49 <= b <= 48 + MOST:
                        pixels.append(b - 48)
                        fresh.append({"i": instructions, "t": len(m.tokens) - first, "v": b - 48, "s": (early or list(recent)[-7:-1]) + [recent[-1]]})
                        since, early = 0, []
                seen = len(m.out)
        chip.feed(m.tokens[start:], check=True)                 # the model must say every one of these tokens itself
        for p in fresh:
            p["ms"] = round((chip.seconds - t0) * 1000)
        record += fresh
        if watch:
            screen(pixels, list(recent), len(m.tokens) - first, instructions, chip.seconds - t0, chip.model is not None)
    return {"wide": WIDE, "high": HIGH, "most": MOST, "instructions": instructions, "tokens": len(m.tokens) - first,
            "execution_mode": "model_checked" if chip.model is not None else "reference_only",
            "tokens_checked_as_the_models_own": chip.checked - c0 if chip.model is not None else 0, "model_seconds": round(chip.seconds - t0, 1),
            "words": WORDS.decode(), "pixels": record}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", action="store_true", help="the reference machine alone, with no model (for trying the program)")
    ap.add_argument("--quiet", action="store_true", help="no picture in the terminal; progress lines only")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    model = None
    if not args.reference:
        t = time.time()
        model = forth35.as_model(forth35.build()).cuda()
        print(f"the machine as a stock model, built in {time.time() - t:.0f}s", flush=True)
    chip, compiled = machine(model)
    result = draw(chip, watch=not args.quiet)
    result["tokens_compiling_the_words"] = compiled if model is not None else 0
    json.dump(result, open(f"{OUT}/replay{'-reference' if args.reference else ''}.json", "w"))
    print(f"\n{result['instructions']:,} instructions, {result['tokens']:,} tokens, {result['tokens_checked_as_the_models_own']:,} checked as the model's own, "
          f"{result['model_seconds']:.0f}s of the model's time; {len(result['pixels']):,} points; recorded in {OUT}/replay{'-reference' if args.reference else ''}.json", flush=True)
