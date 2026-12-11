# Results: hexaforth-16 in Qwen3.5's own layer types

2026-11-16. Code: `fiw/forth35.py`. Tests: `tests/test_forth35.py` (run alone). No
design note was written first; this was built in one go after reading QwenFX.

## In one paragraph

The hexaforth-16 machine was written again as a circuit in the two layer types of
Qwen3.5: gated units, and Gated DeltaNet heads that keep a running state. Its cells
live in that state, one row a cell, found by a one-hot key made from the address.
Compiled with QwenFX's compiler (MIT, Divyansh Agrawal) into a stock
`Qwen3_5ForCausalLM` in bfloat16, it writes the reference machine's trace exactly for
five whole programs, and runs three of them alone from their boot record with
`generate`. This morning's build of the same instruction set needed 53 bits of exact
arithmetic. This one needs the 8 that bfloat16 has.

## Numbers

| | |
|---|---|
| Circuit | 11 layers, 13 memory heads, 8,754 gated units, 809 values |
| Stock model built from it | `Qwen3_5ForCausalLM`, 12 layers, hidden 832, 317,997,600 parameters (mostly the 132,000-token table), bfloat16 |
| Trace | `fiw/spec.py`'s, unchanged |

| Program | Tokens compared | Wrong, circuit | Wrong, stock model |
|---|---|---|---|
| count up from -10 | 210 | 0 | 0 |
| sum of 1 to 100, with two variables | 6,724 | 0 | 0 |
| a word that calls itself 20 deep | 659 | 0 | 0 |
| store, drop two, return, in one instruction | 58 | 0 | 0 |
| "hello" through the character port | 106 | 0 | 0 |

- **Exact in bfloat16.** The compiler's checker confirms that every value the
  circuit makes is one bfloat16 can hold, on all five traces.
- **Running alone.** Given only the boot record, the stock model wrote the rest of
  count up (230 tokens), hello (144) and the recursion (683), each token fed back
  in. All the same as the reference.
- **The check can fail.** One value changed in a trace is reported.

## How it works

- Every `VAL` token writes its cell's row. The key comes from the `ADDR` token
  before it.
- At `STEP` the operands are read: the program counter and depths; then the
  instruction and the tops of both stacks; then one memory cell. They are latched in
  one row.
- Every token of the next record is worked out from the latch and from which write
  was last named.
- The program is not in the weights. It arrives as the boot record, as tokens.

## What is not in it yet

- **Multiply, shifts, the keyboard and the depth ports.** So the kernel does not run
  on it yet.
- **Size.** The program below cell 256, 128 variables, stacks to depth 126. A cell
  outside that is not stored.
- **Faults.** An instruction outside this scope gives a wrong token, not `FAULT`.
- **The fast kernels.** The container fell back to slow reference code for these
  layers. Correct, not quick.
- **Any learned model.** This is the machine alone, not yet beside or inside Qwen.

## Beside it: the routing test on Qwen3.5-4B

The frozen, blind test of `results-lm.md` on the larger, newer model
(4,205,751,296 parameters, bfloat16, one start):

| Frozen, digits hidden | Trained phrasings | Held-out phrasings | By the spelled-out route |
|---|---|---|---|
| Qwen3-0.6B | 100% | 80.3% | 100% / 96.7% |
| Qwen3.5-4B | 100% | 89.7% | 100% / 96.4% |

Each distinct wording is now run through the model once (1,548 wordings for 30,000
questions), which a blind model allows. Reading took 15 s and training 23 s.


## Later the same day: the whole machine, and the kernel

Added: multiply, both shifts, the keyboard, the character and depth ports, a 16-bit
program counter, and memory in 53 pages of 128 cells that cover what the kernel
uses. Every instruction is now in it except a fetch and a load in one (the kernel
has none) and `FAULT`.

| | Small programs | The whole machine |
|---|---|---|
| Circuit | 13 layers, 26 heads | 19 layers, 124 heads, 13,189 gated units |
| Stock model | | `Qwen3_5ForCausalLM`, 20 layers, hidden 2,816, 2,501,103,840 parameters, bfloat16 |

**hexaforth's own kernel, unmodified, runs on it.**

| Typed at the kernel | It printed | Tokens compared | Wrong, circuit | Wrong, stock model |
|---|---|---|---|---|
| an empty line | ` ok` | 15,236 | 0 | 0 |
| `: sq dup * ;` `: cube dup sq * ;` `3 cube .` | `3 cube . 27  ok` | 155,189 | 0 | 0 |

- **In the circuit** every value is checked to be exact in bfloat16. The long
  session took 319 s on the CPU.
- **In the stock model** on the GPU, with the true tokens fed in, the long session
  took 17 s, about 9,000 tokens a second, and 7.6 GB.
- **Running alone**, each token fed back in, the stock model wrote the kernel's
  whole boot (23,780 tokens) the same as the reference. That took 367 s: `generate`
  with the slow reference kernels is about 65 tokens a second.
- All six small programs pass, with the call into another page.

The kernel compiles `sq` and `cube` into its own memory, inside the model's running
state, and then runs them. Nothing in the kernel is ours and no weight is trained.

**Still not there:** instructions not met by these sessions are untested (the
multiply was run 4 times, the depth ports not at all); memory outside the 53 pages
is not kept; the longest run alone is the boot, not the session that defines words;
the fast kernels; and any join to a learned model.
