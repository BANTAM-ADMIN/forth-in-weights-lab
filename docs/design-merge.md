# Design: one set of weights

2026-11-17. Code: `fiw/merge35.py`. Committed before the merged model is built.

## Why

In every experiment so far the language model and the Forth machine are two sets of
weights. The join passes cell values and vectors between them. The user asked why the
merge is not tested. QwenFX has the method and has done it for its own machine and
Qwen3.5-4B (`chipformer.q35.merge`, `chipformer.rv.merge`, MIT, by Divyansh Agrawal).
This uses that method for hexaforth.

## What is built

One checkpoint, a stock `Qwen3_5ForCausalLM`:

- Qwen3.5-4B's matrices padded with zeros from 2,560 wide to 4,864, so its dims never
  read or write the machine's. The norms that see the whole residual are rescaled so
  what Qwen's layers are given is the same.
- The machine's 20 layers first, working only in the added dims, then Qwen's 32.
- The machine's 132,619 tokens after Qwen's 248,320. A text token's row is zero in the
  machine's dims and a machine token's row is zero in Qwen's.
- The machine recompiled for 32 value heads a layer, which is what Qwen3.5-4B has (it
  was built for 16). Checked first on the circuit: four programs and the kernel's boot,
  every token right.

About 11 billion numbers, 22 GB. To fit the 24 GB card, the vocabulary table is held
in memory as its two non-zero blocks. The file on disk is whole and standard.

## What is not built

**One sequence.** Here a sequence is all text or all machine tokens. In a text
sequence the machine's layers are given zeros and add nothing. In a machine sequence
Qwen's layers should add nothing that reaches the output. That second claim is the
one at risk: QwenFX mutes Qwen's layers on machine tokens with a fitted correction,
and this does not. If Qwen's layers have biases that leak, mark 2 will show it.
Putting the machine's steps into the same sequence as the text, written by the model
to itself, needs that muting and a way for the machine to read text. Neither is here.

Nothing is trained for this. The join's learned parts are the wider calculator's
(start 1), learned on the unmerged model and moved across unchanged.

## Marks, fixed now

| | Passes if |
|---|---|
| **1. It is still Qwen.** 144 askings (ordinary questions as chat and in the join's form, and four sums), greedy, 24 tokens, the original against the merged model with the same code | the same 24 tokens on at least 90%; at least 97% of all tokens the same |
| **2. It is still the machine.** The kernel boots in the merged model and compiles the thirteen words; then 76 pairs of numbers through all thirteen operations | every token the merged model's own; every result right |
| **3. The join, on one set of weights.** The wider calculator's start 1, 500 questions in my held-out wording, the merged model as both halves | every score within 1.5 points of the same start on two models |

Mark 1 allows for rounding: the rescaled norms are right "up to one bfloat16 rounding"
(QwenFX's words), and a rounding can tip a close choice of token, after which the two
replies differ from there on.

## What it will show if it passes

That one file, one set of weights, in a standard model class, is a language model
that answers arithmetic by running a Forth kernel held in those same weights. Not that
it does so in one sequence, and not that it is fast: every machine token now passes
through 52 layers 4,864 wide.
