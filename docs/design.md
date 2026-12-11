# Forth in weights: design

2026-11-15. Status: **approved**, with the Docker requirement added by the user.

## Intent

Show that hexaforth's machine can be compiled into the weights of a transformer, the way
qwenputer compiles CHIP-8 and RISC-V: no weight is trained, a compiler computes every
one, and running the model token by token runs the machine exactly.

Why: hexaforth's instruction is a control word with almost no decode, and Forth source,
compiled code and execution are all flat token streams. If the machine compiles into
layers cleanly, a Forth nucleus inside a language model becomes a realistic second
project. This project tests only the first half of that sentence.

## Goals

1. A plain decoder-only transformer whose next-token output is the next token of a
   hexaforth execution trace, exactly, for every instruction in scope.
2. Evidence it is exact: token-for-token agreement with hexaforth's own reference VM
   (`vm.c`, built for 16-bit cells) on generated single-instruction cases and on small
   whole programs.
3. Numbers worth having: layers, width, attention heads, feed-forward units, nonzero
   weights, and trace tokens per instruction.

## Non-goals

- No language model. Qwen is the next project, not this one.
- No speed. The dense forward pass is slow and that is fine.
- No display, disk, tasks or desktop.
- Not the 64-bit machine. Cells are 16 bits.

## Anti-goals

- A model that is "nearly always right". One wrong token is a failure.
- A check that compares the transformer only with a Python model I wrote myself.
  The oracle is `vm.c`. (The hexaforth assessment found four tests that passed while
  testing nothing; every check here reports how many cases it compared and fails on
  zero.)

## Constraints

- Root disk has 18 GB free. Downloads and anything large go on
  `/media/deveraux/STORAGE/forth-in-weights/`. Code and documents live here.
- **Everything that compiles or runs does so inside a Docker container** (the user's
  requirement). The container has no network, runs as the invoking user and not root,
  drops all capabilities, has a read-only root filesystem, and is capped in memory, CPU
  and process count. It sees exactly three things: this project folder (read-write),
  the hexaforth clone (read-only) and the qwenputer clone (read-only). Nothing is built
  or executed on the host. The host does only file edits and `docker` commands.
- Downloads: the qwenputer source (5 MB, already cloned for study) and one Docker base
  image (Python with a C compiler, a few hundred MB, built once with network and then
  run without). numpy is the only library needed.

## Approaches considered

1. **Standalone compiled circuit, checked against `vm.c`.** Chosen by the user.
   Proves the hard part in megabytes.
2. **Inside Qwen3.5-4B from the start.** Needs 8.4 GB of weights and qwenputer's
   recurrent-state memory, with far more to go wrong before anything works. Deferred.
3. **`vm.c` compiled to RISC-V and run on qwenputer's existing CPU.** Quickest route to
   "Forth inside Qwen", but an interpreter on an interpreter that tests nothing new.

Within approach 1, two ways to build it:

- **a. Reuse qwenputer's circuit compiler** (`chipformer/dsl`, `compile.py`, `dense.py`;
  about 600 lines, MIT licence) and write only the hexaforth machine as a circuit, as
  its `chip8.py` does for CHIP-8. *My call: this one.* The compiler is the part already
  proven exact, and it knows nothing about any particular machine.
- **b. Write a compiler from scratch.** More to get wrong, and nothing learned.

## How it works

**The model** is an ordinary transformer: token and position embeddings, attention with
a residual, a gated feed-forward layer, an unembedding. Attention is made exactly
one-hot by scaling, so a head is a lookup. Arithmetic is done by feed-forward units that
are exact on integers.

**Memory is the trace.** The model emits records of the form `ADDR a`, `VAL v`, ...,
`STEP`. Each `ADDR`/`VAL` pair is one write to a cell of machine state. To read a cell,
an attention head finds the latest write to that address earlier in the trace. One
record is one instruction.

**Machine state** (all 16-bit values, one flat array of cells):

| Cells | What |
|---|---|
| 0 - 4095 | memory: code and data (one instruction per cell at 16 bits) |
| next 256 | data stack |
| next 256 | return stack |
| a few more | program counter, data stack depth, return stack depth, output |

Memory is 16,384 cells, not the 4,096 first proposed: at 16 bits the variable form
addresses cells 8192 to 12287, so 4,096 cannot hold it. 16,384 holds hexaforth's whole
kernel (2,048 instructions) and the variable cells, and with the trace position limit
lowered to about a million it keeps the lookup arithmetic inside exact floating-point
range. *My call; the full 65,536 is a later step.* (In the table above, read
"0 - 16383" for memory.)

**Values carry their own bits.** A `VAL` token's embedding includes its 16 bits, so AND,
OR, XOR and invert need no bit extraction. Add and the three comparisons are one sum
and a carry.

**Per instruction the circuit:** reads the program counter and the two depths; reads the
instruction; reads the top and next of the data stack and the top of the return stack;
for the ALU form, selects the input (next, top, memory at top, return top), applies the
operation, and routes the result (top, return top, memory at top); applies the two
stack movements and the return bit; and emits the writes.

## In scope

| Form | Scope |
|---|---|
| Literal | push, and add-to-top, with shifts 0 and 12 (a 24-bit shift is zero at 16 bits) |
| Variable | fetch and store of the 4,096 direct cells |
| Jump, jump-if-zero, call | all, with the 13-bit kernel-or-page target rule |
| ALU operations | pass, the two exchange forms, add, and, or, xor, invert, equal, less, unsigned less, fetch |
| ALU fields | all four inputs, three outputs (top, return top, memory), all stack movements, the return bit |
| Port write | one port only: character out, emitted as an `OUT` token |

**Left out for now**, each because it is big and separable: multiply; the two shifts;
port reads; the stack-depth ports; halt-by-zero is kept. Instructions outside scope must
make the checker stop and say so, never pass silently.

## Testing

1. **Oracle.** Build hexaforth's `vm.c` at `CELL_BITS=16` with a small C harness that
   loads an image, runs N instructions and prints the machine state after each.
2. **Reference model.** A plain Python hexaforth-16 that produces traces. Checked
   against the oracle first, on every in-scope ALU encoding from random states.
3. **Circuit against reference.** The circuit graph evaluated directly (fast, exact),
   compared token for token.
4. **Transformer against circuit.** The compiled weights run through the dense forward
   pass on shorter traces, to show the weights compute what the graph says.
5. **Programs.** A few hand-assembled routines (a counted loop, a sum, a recursive
   call, a store-and-return word, a string printed through the port), run end to end.

Every check prints how many cases it compared and fails if that is zero.

## Left to the builder

- Exact cell numbering and token ids.
- How the stack caches are represented in the trace (whether top and next are cells of
  their own or simply the top entries of the stack arrays).
- Which qwenputer files are copied in versus imported from the reference clone. Their
  licence notice goes with any copy.

## What success looks like

A short report: scope covered, cases compared, mismatches (zero, or the list), the
size of the model, and what the left-out pieces would cost. And a plain statement of
whether this makes the Qwen step look easier or harder than qwenputer's RISC-V.
