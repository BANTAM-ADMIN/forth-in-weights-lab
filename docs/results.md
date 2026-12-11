# Forth in weights: results

2026-11-15. Every number here was printed by the test suite (`./run.sh pytest -s`), run
inside the project's container. 36 tests, all passing.

## What was shown

Hexaforth's 16-bit machine compiles into the weights of a plain decoder-only
transformer. No weight is trained. Run token by token, the transformer writes the
machine's execution trace exactly, for every instruction in scope.

The evidence is a chain of three comparisons, each exact:

| Link | Compared | Mismatches |
|---|---|---|
| Reference model against hexaforth's own `vm.c` (unmodified, built at 16 bits) | 20,658 machine states: all 6,144 in-scope ALU encodings from 3 random states each, plus 2,240 literal, variable and branch cases from two code pages | 0 (18 further cases were skipped because the strict `vm.c` stops on them) |
| Circuit against reference model | 1,237,335 token predictions: one case for each of the 6,144 ALU encodings and 112 literal, variable and branch cases, every predicted position of each trace | 0 |
| Compiled weights, run as an ordinary transformer, against the traces | 3,936 positions over 20 programs, plus two whole programs end to end | 0 |

And six whole programs, on which `vm.c`, the reference model and the circuit all agree
(7,822 token predictions): a counted loop, the sum of 1 to 100 using two of the
one-instruction variables (5050), a word that calls itself 20 deep, a word that is the
single store-drop-two-return instruction, `hello` through the character port, and a
call into another code page with a branch that stays in it.

In the dense run, the largest attention weight of every head at every position was 1.0:
each head looks at exactly one place.

Two tests exist only to show the checks can fail: a trace with one value changed is
reported, and a circuit built with add and and exchanged disagrees.

## Scope covered

| Form | Covered |
|---|---|
| Literal | push and add-to-top, shifts 0, 12 and 24 |
| Variable | fetch and store, the 4,096 direct cells |
| Jump, jump-if-zero, call | all, with the kernel-or-this-page target rule |
| ALU | all four inputs; outputs to top, to return top, to memory, and to the character port; every stack movement; the return bit; operations pass, both exchange forms, add, and, or, xor, invert, equal, less, unsigned less, fetch |
| Halt | a zero instruction produces `HALT` |

That is 6,144 of the 8,192 ALU encodings.

**Not covered:** multiply, the two shifts, port reads, and every port write except
character out (so no stack-depth ports, which the task switch uses). The circuit emits
`FAULT` for these, and a test checks that it does.

## The model

| | |
|---|---|
| Layers | 17 |
| Width (residual dimensions) | 446 |
| Attention heads | 12 |
| Feed-forward units | 720 |
| Vocabulary | 82,440 tokens |
| Parameters | 74,675,564, of which 957,665 are nonzero |
| Nonzero outside the token embedding and unembedding | 4,289 |

The machine itself is those 4,289 weights. Almost everything else is the vocabulary:
65,536 value tokens and 16,900 address tokens, each needing a row in and a row out.

Memory is 16,384 cells and each stack is 256. Trace length is limited to about a
million positions, which is what keeps the lookups exact in double precision.

## Cost per instruction

On the six programs: 1,284 instructions took 7,822 tokens, **6.1 tokens an
instruction** (5.1 to 7.1 by program). The largest possible record was not measured.

The store-drop-two-return instruction is one record of nine tokens:

    @0x2000 =0xbeef  @sp =0x0000  @rsp =0x0000  @pc =0x0005  STEP

That is the instruction's whole effect, visible: one store, both depths, the return.

## What surprised me

**It worked almost at once.** The circuit predicted its first program correctly on the
first run and then passed all 6,144 encodings without a change to it. The bugs found on
the way were in my test generator and one test, both caught by `vm.c`. I think that is
a property of the machine: there is no decode to get wrong. The instruction's fields
are used directly as conditions, exactly as they are in the Verilog.

**The machine is tiny and the vocabulary is not.** 4,289 weights against 950,000 for
the tokens.

## Easier or harder than qwenputer's RISC-V?

By this evidence, mixed.

- **Simpler to describe.** The circuit is about 200 lines. Decode is a handful of
  bit patterns.
- **More layers than I guessed**: 17, against the 11 qwenputer reports for RISC-V. The
  depth comes from reads that depend on each other (the program counter, then the
  instruction, then memory at the top of the stack, then memory at that value) and was
  not optimised at all.
- **More tokens per instruction**: about 6, where qwenputer's RISC-V trace records are
  mostly 1 to 3. A stack instruction changes more state than a register write: a stack
  cell, one or two depths, and the program counter. I flagged this as a risk before
  starting and it is real.

Most of that cost is the trace format, not the machine. This format writes the program
counter and both depths explicitly in nearly every record. qwenputer's RISC-V format
leaves the program counter implied and counts forward. Doing the same here for the
program counter and the depths would bring a typical instruction to about 2 tokens.

## What the left-out pieces would need

| Piece | What it takes |
|---|---|
| Shifts | A selection over 16 shift amounts of the input's bits. Small. The result's value is a weighted sum of selected bits. |
| Multiply | The hard one. A 16 by 16 product is 256 bit products, which is direct but wide; qwenputer spreads a multiply over several tokens. |
| Stack-depth ports | A write to the depth cell with nothing else changed. In this representation that is nearly free, because a stack is its array and a depth is just a cell. Tasks would then work. |
| Port reads | The depth reads are a value already in hand. Character input needs tokens injected from outside, as qwenputer does for keys. |
| The full 65,536 cells | The keyed lookup's arithmetic exceeds exact double precision. It needs the address split across two lookups, or memory moved into recurrent state as qwenputer does. |
| Running the real kernel | Shifts, the depth ports and a build of the 16-bit nucleus. The kernel is 2,048 instructions and fits. |

## What this does not show

- Nothing about a language model. No Qwen, no recurrent-state memory. Memory here is
  attention over the whole trace, which is why it is slow and position-limited.
- Nothing about speed. The dense forward pass is quadratic in trace length.
- The circuit was checked at stack depths 4 to 8. Depths up to 250 were checked between
  the reference model and `vm.c`, not through the circuit.
- The review of this work was by its author. No second reader has checked it.

## How to rerun

    ./run.sh --build          # once; the only step that uses the network
    ./run.sh pytest -s        # everything else runs with no network, not as root
    ./run.sh python -m fiw.build --out out/model
