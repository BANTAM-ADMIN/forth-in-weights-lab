# The reflex test: a model that learns to use the machine's arithmetic directly

2026-11-16. Chosen by the owner over `design-tiny-test.md`, which this replaces as the
next experiment.

## The idea

Every design so far has the model use the machine like a person at a keyboard: write a
program, wait, read the answer. But the machine is layers. Its adder, its multiplier
and its comparators are lanes beside the model's own. A learned layer could put two
numbers on the machine's input lanes and read the result off its output lane, inside
one step, with no program, no trace and no tokens.

That makes the machine less a computer in the model's head and more an organ: an exact
sense of arithmetic.

## Why it might be learnable by ordinary training

Training signals cannot pass back through the machine's memory lookups, which are
all-or-nothing. But the arithmetic is built from ordinary gated units, and the
compiled circuit is a continuous function: give it numbers that are not quite whole
and it gives back something nearby. So the pull toward right answers can reach back
through the organ to whatever feeds it.

If that works, the model needs no demonstrations of how to use the machine. It is
shown questions and answers, exactly as a plain model is, and finds the organ by
itself.

## The question

Trained only on questions and answers, does a small model learn to route numbers into
the frozen arithmetic and read the result? And does it then get right what the same
kind of model without the organ gets wrong?

## What would count as an answer

Stated before running.

- **Yes:** the model with the organ is right on at least 99% of fresh questions for
  every operation, including multiplication, and the plain model is below 50% on
  multiplication.
- **The organ did not help:** the plain model matches it.
- **It could not find the organ:** the model with the organ stays near chance. That
  would mean the pull toward right answers is too weak or too noisy to teach routing,
  and that demonstrations are needed after all.

## The organ

The machine's ALU, built with the same formulas as `fiw/circuit.py` and compiled the
same way, into frozen gated units. Two operands in, each as a value and its 16 bits.
Eight results out, one for each operation:

    add   and   or   xor   multiply   equal   less (signed)   less (unsigned)

All at hexaforth's 16 bits, so add and multiply wrap at 65,536, and the three
comparisons give 65,535 for true and 0 for false, as the machine does.

Before any training the organ is checked against the reference model on whole
numbers. It must agree exactly.

## The task

A question is two 16-bit numbers and an operation, in one of two layouts, after a few
numbers that have nothing to do with it:

    9131 207 60000   Q 37 * 144 =        ->  5328
    512              Q * 37 144 =        ->  5328

The distractors and the two layouts are there so that the model cannot learn "always
take the first and third token". It has to find the operands by what is around them.
Three of the operations give a different answer if the operands are swapped, so it has
to get the order right too.

## Two models

**The plain model** is an ordinary small transformer. It reads each number as its
value and its bits and writes the answer as 16 bits.

**The model with the organ** has a small learned transformer that reads the question,
and then three learned decisions at the `=`:

- which token is the first operand,
- which token is the second operand,
- which of the organ's eight results is the answer.

The operands reach the organ along a fixed path: whatever the model looks at is what
arrives, value and bits. Only *where it looks* is learned. The organ is frozen. The
answer is read off its output lane.

During training these decisions are soft: the model looks mostly at one token and a
little at others, and the organ, being continuous, gives back something between. As
training goes on the looking is sharpened. At test time every decision is hard, one
token and one result, so what runs is the exact machine arithmetic and nothing else.

Both models see only questions and answers. Neither is told what the organ is, which
lane is which, or which token is an operand.

## What is measured

1. Fresh questions, by operation, with hard decisions.
2. Whether the model with the organ, when right, is right *because* it used the
   organ: its routing is read out and compared with the true operands.
3. How quickly each is learned, by operation.
4. The plain model given several times the training, to show that a gap is not
   undertraining.

## What this would and would not show

**Would:** that a model can find and use exact arithmetic sitting in its own layers
from answers alone, and that this is what makes it right.

**Would not:**

- **Chains.** One operation, one step. Two operations in a row need the first result
  as bits again, and the machine itself gets those by writing the value out as a token
  and reading it back. That is the bridge to the slower, program-running way of using
  the machine, and it is the natural second experiment.
- **Anything about language.** The questions are symbols.
- **A new idea in general.** Networks with exact arithmetic units built in, which
  learn to route numbers to them, have been studied before (neural arithmetic logic
  units and their successors). What is particular here is that the unit is the real
  ALU of a real machine, compiled from the same description, with its wrap, its
  comparisons and its bit operations, and that it is the fast half of a machine whose
  slow half can run programs.

## What it needs

- PyTorch in the container, the CPU build: about 200 MB to download at image build.
  The models are a few thousand to a million parameters and the sequences a dozen
  tokens, so no GPU is needed. Nothing else about the sandbox changes.
- New code: `fiw/organ.py` (the organ and its check) and `fiw/reflex.py` (the task,
  the two models, training, measurement).
