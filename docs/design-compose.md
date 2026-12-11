# The composition test: two operations in a row, with nothing written out

2026-11-16. Follows `design-reflex.md`. Written before anything here was run.

## What the reflex test left open

One operation, one step. And it showed two things to design around:

- The training that works is not pulling answers back through the arithmetic. It is
  trying every choice on the exact organ and raising the chance of the ones that give
  the right answer.
- A model that can see the numbers will do easy work itself and use the organ only to
  say the result. A score cannot tell that apart from using the organ. Routes can.

## The question

Can a model learn, from final answers alone, to run one organ operation, feed the
result into a second, and give that? Nothing is written out as a token in between.

## Part 1: the result as bits again (no learning)

The organ takes each operand as a value and its 16 bits, and gives back a value only.
The machine gets the bits by writing the value as a token and reading it back. Here a
fixed circuit does it instead: the adapter.

- Split the value into four base-16 digits, top down, with the compiler's own
  `floor_div`. Then the four bits of each digit, with its own `bits`.
- About 300 gated units in 4 layers, compiled the same way as the organ.

Checked before any training:

- the adapter on all 65,536 values, exact;
- organ, adapter, organ, for all 64 pairs of operations, against whole-number
  arithmetic, including the edge values.

## Part 2: the task

Three 16-bit numbers and two operations, in one of two shapes, after up to three
numbers that do not matter:

    7 40112   Q ( 37 * 144 ) + 9 =      ->  5337
    513       Q 37 * ( 144 + 9 ) =      ->  5661

All eight organ operations in both places: 128 kinds of question. Sixteen of the 128
are never trained on, and are measured separately.

## The model

A small learned transformer reads the question. At the `=` it makes six choices:

- first step: which number is each operand, and which of the eight results;
- second step: the same, but each operand may also be the first step's result.

Then: organ, adapter, organ. The answer is the second result. Everything is fixed
except the six choices.

Two versions:

- **Blind.** The learned part sees what kind each token is, but not the numbers. It
  cannot do any arithmetic itself, so a right answer has to have come from the organ.
  This is the clean version.
- **Sighted.** It sees the numbers too, as in the reflex test. Its routes are recorded
  to see what it does given the chance.

## Training

Answers only. For each question every first step is run on the organ (288 of them),
and every second step that could follow. Each whole route is right or wrong. The loss
is minus the log of the chance of taking a right one. About 4,000 organ runs a
question, which the GPU does easily.

When measured, the model makes its six choices once, with no answer in sight, and the
chain is run once.

## What would count as an answer

- **Yes:** the blind model is right on at least 99% of fresh questions of the kinds it
  trained on, and on at least 99% of those its second step uses the first step's
  result. The plain model, with several times the parameters, is below 50% on
  questions that have a multiplication.
- **It learned routes but not the rule:** right on trained kinds, poor on the sixteen
  held-out kinds. My guess is at least 90% there for the blind model, since which
  operation to use can be read off one token. I am not sure of it.
- **No:** it does not find the two-step route from answers alone. Then the next thing
  to try is the easier half: first step given, learn only the second.

## What this would and would not show

**Would:** that a result computed inside the layers can be used as an operand by
another computation inside the layers, exactly, and that a small model can learn to
arrange that from answers alone.

**Would not:**

- **Longer chains.** Two steps, both chosen at once. Trying every route grows too fast
  beyond that. Longer chains need a search that keeps only the likeliest partial
  routes, which is not built.
- **Novelty in the learning method.** Learning a short program from its answers by
  summing over the programs that work is an established idea. What is particular is
  what the program runs on.
- **Language.** The questions are symbols.
