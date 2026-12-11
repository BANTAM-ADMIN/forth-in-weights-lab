# Results: one set of weights

2026-11-17. Design and marks, written first: `design-merge.md`. Code: `fiw/merge35.py`.

## In one paragraph

The merged model was not run whole. It is 20.7 GB before its vocabulary table, on a
24 GB card, and the disks have no room for the 22 GB file. Its parts were checked one
at a time instead, and they say this. The machine's 20 layers, exactly as the merged
model would hold them, compile the calculator's words and run it with every token
right. Qwen's layers given nothing add exactly nothing. But Qwen with the merged
model's rescaled norms is not quite Qwen: it gave the same 24 tokens on 80% of
askings where I had set 90%. And working through why the parts suffice showed that
this merge, with text and machine tokens in separate sequences, proves little that
was not already true.

## Against the marks

| | Needed | Found |
|---|---|---|
| 1. It is still Qwen (144 askings, same 24 tokens / tokens the same) | 90% / 97% | **79.9% / 91.2%, by an approximation** (below). Missed |
| 2. It is still the machine | every token its own, every result right | Met, for the machine's layers in the merged layout run alone: 1,497,847 tokens compiling the thirteen words and 882,952 in 988 calls, none wrong |
| 3. The join on one set of weights | within 1.5 points | Not run: the whole model does not fit |

## The parts

**The machine's layers as the merged model holds them.** 4,864 wide, working in dims
2,560 and up, recompiled for 32 value heads. As a stock model with nothing of Qwen's
in it (9.6 GB), it booted the kernel, compiled the thirteen words and answered 988
calls across all thirteen operations: 2,380,799 tokens, every one its own, every
result right, at 5,600 tokens a second.

**Qwen's layers given nothing.** A sequence of zeros through the original
Qwen3.5-4B: the largest value anywhere in its 32 layers is exactly 0. It has no bias
parameters. In the merged model a machine token is zero in Qwen's dims, so in a
sequence of machine tokens Qwen's layers add nothing and the machine's output is
what the output layer sees.

**Qwen with the merged gains.** Widening changes how many dims each norm averages
over, and the method corrects for it by rescaling each norm's gain. A gain is stored
in bfloat16, eight bits. I gave the original model the gains the merged model would
hold, rounded as it would round them (65 norms), and compared replies. This puts one
more rounding in than the merged model has, so it is somewhat worse than the real
thing. Same 24 tokens: 115 of 144 askings. Tokens the same: 91.2%. Where they part,
both replies are sensible and go on meaning the same: "ultimately leading to the
reconciliation of" against "ultimately forcing their families to reconcile". So the
merged model is very nearly Qwen and not exactly Qwen, and the mark I set was too
tight for eight bits.

## What working this through showed

With text in one sequence and machine tokens in another, the merged model is two
blocks that never meet. Qwen's matrices are zero wherever the machine's dims are,
the machine's are zero wherever Qwen's are, a text token is zero in the machine's
dims and a machine token in Qwen's. Run on text, the machine's layers are given
zeros. Run on machine tokens, Qwen's are. It computes what the two separate models
compute, less the rounding above. One file in a standard class is tidier, and it is
not a new ability.

**The merge that would mean something is one sequence:** the question, then the
machine's steps written by the model to itself, then the answer, all in one stream.
That needs three things this does not have:

- **Muting.** In one stream, Qwen's attention at the answer sees every machine token
  before it, hundreds or thousands of positions carrying nothing, and its running
  state decays across them. QwenFX fits a correction for this (`chipformer.q35.mute`).
- **A way to hold it.** Stored whole it does not fit this card. The zero padding
  need not be stored: the same sums can be done on the two narrow stacks side by
  side. That is a custom executor, not a stock model class.
- **The join inside the stream.** Writing the numbers in as machine tokens and
  reading the result off the machine's own output tokens, at the right positions.

## Slips

- The first build was killed for memory, and would have written a 22 GB file to a
  disk with 23 GB free. I had not sized either. The builder now writes a file only
  when told where.
- Mark 1 was set without working out what eight-bit gains cost.
- I proposed the separate-sequence merge to the user as a test before seeing that
  it is true by construction.
