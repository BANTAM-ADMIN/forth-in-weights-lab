# The real kernel, in the compiled machine

2026-11-15. Follows `results.md`. Every number here was printed by `./run.sh pytest -s`
(46 tests, all passing) or by `./run.sh python -m fiw.build --out out/model`.

## What was shown

Hexaforth's own 16-bit kernel boots inside the compiled circuit, reads Forth typed at
it, compiles new words into its own memory, and runs them. No weight is trained and
nothing in the kernel is ours: the image is built by hexaforth's cross-compiler from
its `nuc.fs`, unmodified (`kernel/build.sh`).

The text typed:

    : sq dup * ;
    : cube dup sq * ;
    3 cube .

What the machine printed, through its character port:

    : sq dup * ;  ok
    : cube dup sq * ;  ok
    3 cube . 27  ok

`cube` is a word built on a word the machine had compiled a moment earlier.

| Session | Instructions | Tokens | Predictions compared | Mismatches |
|---|---|---|---|---|
| boot, one empty line | 2,603 | 23,780 | 15,236 | 0 |
| define `sq`, use it | 14,837 | 100,722 | 92,140 | 0 |
| define `sq`, then `cube` on it, use it | 24,788 | 163,811 | 155,189 | 0 |
| nine lines, in five traces (below) | 121,950 | 814,843 | 768,701 | 0 |

For each session three things agree: `vm.c` (final program counter, both stacks, the
cell under each stack, all 65,536 cells of memory, and the output), the reference
model, and the circuit's prediction of every token after the boot record. About 6.2
tokens an instruction. The boot record is about 8,600 tokens: the kernel image and the
text to be typed.

## What had to be added

Measured first, by profiling the kernel in `vm.c` (`kernel/prof.c`):

| Needed | Why | How |
|---|---|---|
| Multiply | Number parsing and `*`. Three or four in a session. | The low 16 bits of N×IN are the low 16 bits of a sum, over the bits of IN, of shifted low parts of N. One unit of 16 terms, then one division by 65,536. |
| Both shifts | About 400 in a session, by 0 to 15 and by 63. | Sixteen conditions on T's low six bits, each selecting a shifted input. |
| Key read, key ready | The prompt. | The text is written to a tape of cells at boot. A key read takes the next cell and moves a count. A read past the end is `HALT`. |
| All 65,536 cells | New words are compiled at cell 16,384 and up. | Trace positions are limited to 262,144 (was 1,048,576) so the lookups stay exact. |
| A cell under each stack | The kernel runs instructions with an empty stack. `vm.h` has these cells; the first model did not. | Two cells. |

Not needed, and still `FAULT`: the stack-depth ports (the prompt never switches tasks)
and every other port.

All 8,192 ALU encodings are now in scope. Reference against `vm.c`: 26,705 states at
depths 4 to 250 (115 skipped) and 8,123 at depths 0 to 2. Circuit against reference:
1,643,572 token predictions over every encoding, 0 mismatches.

## The model now

| | Before | Now |
|---|---|---|
| Layers | 17 | 17 |
| Width | 446 | 489 |
| Attention heads | 12 | 14 |
| Feed-forward units | 720 | 916 |
| Vocabulary | 82,440 | 132,619 |
| Parameters (nonzero) | 74,675,564 (957,665) | 131,249,556 (1,260,231) |
| Nonzero outside embedding and unembedding | 4,289 | 5,781 |

The whole machine, with multiply, shifts, the keyboard and four times the memory, is
5,781 weights.

## What this does not show

- **The weights themselves were not run on the kernel.** The dense forward pass is
  quadratic in trace length, so it was run on short traces only (3,829 positions, peak
  attention 1.0). The kernel sessions were checked through the circuit graph, which is
  what the weights are compiled from.
- **One trace is short, and the step between traces is the harness's.** A trace holds
  about 40,000 instructions. A longer session is several traces, and the record that
  starts each one is written by the harness from the trace before it, not by the
  circuit.
- **No language model.** The text is given, not written by a model.
- **Stacks past either end are not compared.** `vm.c` leaves them undefined.
- **No second reader has checked this.** As before.

## Sessions longer than one trace

A trace is limited to 262,144 positions. A session goes past that the way a long
conversation goes past a context window: when a trace is nearly full, a new one starts
from a boot record that is the whole machine as the old trace left it (every cell that
is not zero: about 8,600 tokens for this kernel). That record is worked out from the
old trace's tokens alone; no VM is consulted. The same step types more text when the
kernel is waiting for a key: `HALT` at the end of the text means "waiting", and the
next trace starts there with more on the keyboard.

Nine lines typed, with a counted loop, a variable and two recursive words:

    : sq dup * ;
    : cube dup sq * ;
    variable total
    : sum-cubes 0 total ! 6 1 do i cube total +! loop total @ ;
    sum-cubes .
    : fib dup 2 < if exit then dup 1- recurse swap 2 - recurse + ;
    10 fib .
    : fact dup 1 > if dup 1- recurse * then ;
    7 fact .

It printed 225, 55 and 5040. That is 121,950 instructions in five traces, and `vm.c`
run straight through on the same text ends in the same state. A second test types
the `sq` session seven characters at a time and gets the same output in the same
number of instructions.

## What surprised me

The kernel found the one thing the instruction tests had missed. Every earlier test ran
with at least four cells on each stack. The kernel's first instructions run with none,
and `vm.c` has a cell there that the model lacked. The reference model stopped on the
kernel's first few hundred instructions until it was added.

Multiply was the piece expected to be hard. It is two units.

## How to rerun

    ./run.sh --build                                 # once; now also installs gforth
    ./run.sh sh kernel/build.sh                      # hexaforth's own kernel, 16-bit
    ./run.sh python -m fiw.kernel kernel/sessions/cube.txt
    ./run.sh pytest -s
