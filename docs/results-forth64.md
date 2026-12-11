# Results: hexaforth-64 as a circuit

2026-11-17. Design: `design-forth64.md`. Code: `fiw/forth64.py`, `fiw/ref64.py`,
`fiw/spec64.py`. Tests: `tests/test_forth64.py`, `tests/test_ref64.py`. On the branch
`forth64`. The circuit was built and checked on a CPU; the model was then run on the card.

## In one paragraph

hexaforth with 64-bit cells, which is the machine as its author means it, is now a
circuit in Qwen3.5's layer types, and its real 64-bit kernel boots in that circuit and
takes Forth typed at it: 423,273 tokens of a session that defines a word and squares
100,000, none wrong, every value inside the network checked to be exact in bfloat16.
`100000 dup * .` prints 10000000000 where the 16-bit machine printed 57600. As a
stock model on the card it boots the same kernel and answers four lines typed at it,
681,651 tokens, every one the model's own.

## What was checked

| | Result |
|---|---|
| The reference machine in Python against hexaforth's own `vm.c`, six sessions | prints the same, to the byte |
| The circuit against the reference, eleven small programs (sums that carry through all four quarters, wide literals, variables, a loop, a call, memory, logic, comparisons, shifts, products that overflow, stack moves) | every token right |
| The real 64-bit kernel booting to its first prompt | 20,962 tokens, none wrong |
| `: sq dup * ;` `100000 sq .` `3000000000 2 * .` typed at it | 423,273 tokens, none wrong; it printed 10000000000 and 6000000000 |
| Exactness | every value at every token inside eight bits, by QwenFX's checker |

The circuit is checked by the compiler's own evaluator, which works in the arithmetic
the model will use. That is how the 16-bit circuit was checked before it was made into
a model, and that model then agreed with it on every token.

## As a model on the card

`./forth64.sh`, `fiw/repl64.py`. A stock `Qwen3_5ForCausalLM` in bfloat16:
7,897,066,528 numbers, 13.8 GB on the card, built in 49 s. The reference machine runs
ahead and the model is checked to say each token itself.

| Typed | Printed | Instructions | Tokens | Time |
|---|---|---|---|---|
| (boot) | `ok` | 2,583 | 20,962 | 5 s |
| `100000 dup * .` | `10000000000 ok` | 17,474 | 170,213 | 27.6 s |
| `: sq dup * ;` | `ok` | 7,171 | 63,640 | 10.2 s |
| `3000000000 sq .` | `9000000000000000000 ok` | 33,330 | 341,904 | 55.1 s |
| `-7 3 * .` | `-21 ok` | 9,819 | 84,932 | 13.7 s |

Every token was the model's own. About 6,200 tokens a second, 620 instructions a
second: a little over half the 16-bit machine alone on the same card (12,000 and
about 1,900). Most of a line's cost is the kernel reading the text; printing a
19-digit number is long division, digit by digit.

## The machine

| | 16-bit | 64-bit |
|---|---|---|
| Layers | 20 | 29 |
| Width of the model | 3,072 | 6,144 |
| Heads holding cells and looking things up | 138 | 215 |
| Logic units | 13,189 | 37,547 |
| Tokens | 132,619 | 75,275 |
| Numbers in the model, as a whole checkpoint | 2.8 billion, 5.3 GB | 7.9 billion, 13.8 GB on the card |
| Tokens an instruction | 5.9 to 6.7 | 8.1 to 9.4 |
| Boot to the first prompt | 2,604 instructions | 2,583 |

There are fewer tokens because memory is 8,192 cells where the 16-bit machine has
65,536, and each has an address token.

About half the logic is the multiplier: 19,000 units and five of the layers.

## How it went

- **The first build of the circuit ran every small program right.** The design is
  the 16-bit one made wide, and that carried over.
- **The multiplier worked the first time too.** It is in base 4: 32 digits a side,
  528 digit products for the low 64 bits. A column of them sums to at most 158, which
  stays inside eight bits. Each sum is split into base-4 digits and summed again,
  twice, and the two numbers left are added with every carry found at once.
- **One fault, and it was mine.** The first typed session had 31 tokens wrong of
  423,273. A word defined at the prompt is compiled at cell 4,096, which I had left
  out of the machine's memory, so the machine fetched nothing where its new code was.
  With those pages kept, none wrong.

## What this is not, yet

- **Not fast.** About a third of the 16-bit machine's instructions a second.
- **No display.** The kernel here is built without one. hexaforth's desktop needs
  10,944 more cells of memory for a 512 by 342 screen and the rest of its system
  code.
- **Memory is small:** 30 pages of 128 cells are kept, the ones the kernel uses, with
  four pages for words defined at the prompt.
- **Each test once.** One long session. `FAULT` is not built.
