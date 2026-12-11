# A tiny test: a model trained with the computer inside it

2026-11-16. Status: **proposed**, waiting for the owner's approval. Nothing here is
built.

## The question

If a small transformer is trained from scratch with the hexaforth machine frozen
inside it, sharing its stream of tokens, does it learn to use the machine? And does
that make it better than the same transformer without one?

"Use" means two learned skills: writing a request the machine can run, and reading
the result back. Nothing is called from outside.

## What would count as an answer

Stated before running anything, so the result cannot be fitted to afterwards.

- **Yes:** the model with the machine is right on at least 95% of fresh questions
  like its training ones, and at least 90% of questions larger than any it trained on,
  while the plain model is below 50% on questions that involve multiplication.
- **The machine did not help:** the plain model does as well. Then the task was too
  easy, and the second task (below) is the real test.
- **It could not learn to use it:** the model with the machine fails to write working
  requests even here, the easiest case there is. That would be an important negative
  result, and it would say the hand-off is harder to learn than I have been assuming.

I also predicted that reading would be learned before writing. The training curves
will show whether that was right.

## The task

Arithmetic puzzles, exact, in the machine's 16 bits (so answers are modulo 65,536):

    ( 37 * 144 ) - 1289        ->   4039

Operations: add, subtract, multiply, and, or, exclusive-or. Operands 0 to 4,095.
Expressions with 1 to 4 operations in training, written with brackets, so the model
has to work out the order.

**Why this task.** Small transformers are known to be poor at exact multiplication
and at long chains of arithmetic, so a plain model should struggle. For the machine it
is seven instructions. And it has natural ways to ask for more than was trained on.

**It is not all equally hard, on purpose.** The model is given each number's bits, so
and, or and exclusive-or are easy for a plain model, addition is moderate, and
multiplication is hard. Results are reported by operation. That gives a graded
picture of where the machine matters, not one headline number.

## Three models, same size, same data, same training

| | What it writes | What it must learn |
|---|---|---|
| **A: plain** | the question, then the answer | to do the arithmetic in its weights |
| **B: machine inside** | the question, a program, *(the machine writes the trace)*, the answer | to write the program and read the result |
| **C: imitator** | the question, a program, the trace, the answer | the same as B, and to produce the trace itself |

C is the control that matters most. It gets exactly B's data and must do the
machine's job too. B against C separates "having an exact machine" from "having been
shown what an exact machine does". My expectation is that C's errors compound as
questions get longer, since one wrong token corrupts everything after it.

A is given every advantage: its sequences are shorter, so it sees more questions per
second, and it will also be run for several times as many steps, to show that any gap
is not undertraining.

## What one question looks like, for B

    Q ( 37 * 144 ) - 1289 =                              the question (given)
    BOOT @0 =lit37 @1 =lit144 @2 =mul @3 =lit1289        the program (the model writes this:
         @4 =invert @5 =add1 @6 =add STEP                 16 tokens here)
    @ds[0] =37 @sp =1 @pc =1 STEP ...  HALT              the trace (the machine writes this:
                                                          46 tokens here)
    =4039 END                                            the answer (the model writes this)

Checked while designing: a bare program is a valid starting record for the machine as
it stands, the circuit predicts all 46 tokens of this trace, and the answer always
sits six tokens before `HALT`.

Things worth noticing:

- **The program is real machine code.** There is no subtract instruction in hexaforth.
  The model has to learn that minus is three instructions: invert, add one, add.
- **The model types its own "enter".** Writing `STEP` ends the program and hands over.
- **The machine is unmodified.** The same circuit and weights that were verified
  against `vm.c`. No change, so no new verification.
- **Turn-taking is a fixed rule,** part of the model's own code: the machine writes
  from the token after the program's `STEP` until it writes `HALT` or `FAULT`. The
  learned part writes otherwise.

## How the model sees tokens

There are 132,619 machine tokens, most of them one of 65,536 values. Learning a
separate embedding for each would need every number to be seen many times.

So the learned part reads each token as its kind (value, address, or one of about
twenty others) plus its 17 bits, through a learned projection. It writes a token the
same way: a kind, and bits. A token counts as right only if the kind and every bit are
right. This is the same for all three models.

## Why training does not need the machine running

The machine is frozen and exact, and no training signal passes back through it. So
its part of every sequence can be produced ahead of time by the reference model, and B
is trained as an ordinary transformer on sequences that contain the machine's tokens,
with the loss counted only on the tokens B writes.

That is the same as training with the machine live inside: the frozen lanes would
write exactly those tokens, and they contribute nothing to the loss.

The final measurement does not use this shortcut. The learned weights and the
machine's compiled weights are run together, free, on one stream, and what the
machine's weights write is compared with the reference.

## Size

- **Model:** 6 layers, width 256, about 5 million parameters. Positions are relative,
  so that "six tokens before `HALT`" means the same thing at any length.
- **Sequences:** about 140 tokens in training, up to about 300 in the larger tests.
- **Data:** 300,000 questions. The generator makes about 500 a second on one core, so
  a few minutes. Every example is checked twice: the machine must halt, and its answer
  must equal the expression worked out independently in Python.
- **Training:** about 20,000 steps a model. My estimate is 20 minutes each on the
  4090; this is a guess until measured.

## What is measured

1. **Fresh questions like the training ones.** By operation, and by size.
2. **Larger questions:** 5 to 8 operations, never trained on.
3. **Held-out numbers:** a tenth of operand values never appear in training.
4. **For B and C, where it went wrong:** a wrong program (which the machine runs
   faithfully), a fault, no halt, or a correct run misread.
5. **Reading and writing separately, through training:** given a correct trace, can it
   read the answer? Given the question, does its program run to the right answer?
6. **The whole thing on the real weights:** a sample of questions end to end with the
   machine's compiled weights writing the trace.

Programs are judged by running them, not by matching a reference program, since more
than one program can be right.

## A second task, only if the first works

The first task shows hand-off. The second would show what a machine gives that depth
cannot: as many steps as the problem needs.

    start with x. Do  x <- a*x + b  (mod 65,536), n times.

For the machine this is a fixed twelve-instruction loop, whatever n is. A plain model
has a fixed number of layers and must do all n steps in them. Train with n up to 16,
test up to 64. I would expect A to fail, C to decay with n, and B to stay flat. Its
trace grows with n, to roughly 700 tokens at n = 16.

## What this would and would not show

**Would:** that a transformer trained from scratch can learn to hand work to an exact
machine in its own stream and read it back, with nothing outside; how that compares
with learning to imitate the machine; and whether it holds on larger problems.

**Would not:**

- Anything about language. The questions are symbols.
- That the two halves are one uniform set of weights. They run at different
  precisions and are joined by a fixed rule. That is the precision problem in
  `THOUGHTS.md`, and this test goes around it, not through it.
- That a real model would benefit. This is the easiest case, chosen to find out
  whether the mechanism can be learned at all.
- That the model "discovers" the machine. It is shown worked examples. Learning to use
  it without being shown is a different and harder experiment.

## Approaches considered

1. **Machine tokens made ahead of time; assemble for the final run.** Chosen. Fast,
   and goes around the precision problem honestly.
2. **The machine live inside the training code,** as a 64-bit island. The same result
   for much more work.
3. **Fine-tune the small Qwen instead.** It already knows arithmetic and Python, so
   the result would say more about Qwen than about the mechanism.

## What it needs

- **PyTorch and GPU access in the container.** About 7 GB onto the root disk, which
  has 25 GB free, and the GPU passed through. Still no network at run time, not root,
  read-only filesystem.
- **New code,** all under `fiw/tiny/`: the question generator, the model, training,
  and the measurements. Nothing existing changes.

## Left to the builder

- Learning rate, batch size and schedule.
- Exactly which relative-position scheme.
- How the 300,000 questions are split across sizes and operations.
