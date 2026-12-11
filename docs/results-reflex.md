# Results: the reflex test and the composition test

2026-11-16. Designs: `design-reflex.md`, `design-compose.md`. Code: `fiw/organ.py`,
`fiw/reflex.py`, `fiw/compose.py`. Raw results: `out/reflex/`, `out/compose/`.
Everything ran in the container on the RTX 4090.

## In one paragraph

A small model with the machine's arithmetic frozen in its layers learns, from answers
alone, to send numbers to it and read the result. With a fixed circuit that gives a
result its bits back, it also learns to run two operations in a row with nothing
written out between them, and does so on kinds of question it never trained on. A
plain model several times larger does not learn multiplication either way. Two things
did not work as designed and are part of the result: training by pulling answers back
through the arithmetic, and training on one set of numbers per question.

## The organ and the adapter (no learning)

| Check | Result |
|---|---|
| Organ, 8 operations, 200,100 pairs of numbers including edges | all exact |
| Organ against the reference machine, instruction by instruction | all exact |
| Adapter (value to value and 16 bits), all 65,536 values | all exact |
| Organ, adapter, organ: 64 pairs of operations, both shapes, 22,744 triples | all exact |

The organ is 71 gated units in 2 layers. The adapter is 298 in 4.

## One operation (the reflex test)

Fresh questions, every choice hard. The model with the organ has 115,400 learned
parameters.

| Model | Training | Multiply | Less-than, signed / unsigned | Other five |
|---|---|---|---|---|
| Plain, 800,016 parameters | 21 s | 0.7% | 1.4% / 5.8% | 99.6–100% |
| Plain, 800,016, ten times the steps | 325 s | 25.8% | 100% / 100% | 100% |
| Plain, 4,752,400 | 997 s | 29.9% | 100% / 100% | 100% |
| Organ, soft choices (as designed), 4 starts | 75 s | 92–100% | 0–100% | 0–100% |
| Organ, every choice tried, 8 starts | 15–18 s | 99.9–100% | 99.2–100% | 99.8–100% |

Against the criteria stated beforehand: **yes**, but not by the method designed.

- **The designed method was unreliable.** Soft choices with the training signal
  passed back through the organ got the operand order or the result lane wrong on
  some starts, and one start was poor on most operations. Widening the slope that
  comes back through the comparisons did not fix it.
- **What works** is to try every pair of tokens and every result on the organ with
  whole numbers, and raise the chance of the choices that give the right answer. The
  organ only has to be exact.
- Four of the eight starts were run after the method was settled (seeds 11 to 14).

### It does the easy work itself

Reading out what one trained model does (`fiw/reflex_routes.py`, seed 2):

- **Multiply:** feeds the two operands, reads the multiply result. Every time.
- **Less-than:** works out the answer in its own learned weights, then feeds `a, b`
  to the organ's *equal* for "no" and `b, b` for "yes". The organ's comparators are
  not read.

So a right answer is not evidence that the organ did the work. The route is.

## Two operations in a row (the composition test)

Questions like `Q ( 37 * 144 ) + 9 =` and `Q 37 * ( 144 + 9 ) =`, all eight
operations in both places. 112 kinds trained on, 16 held out. 20,000 fresh questions
for each figure. The chain model has 124,754 learned parameters.

| Model | Trained kinds | Held-out kinds | Route as the question spells it |
|---|---|---|---|
| Plain, 800,784 parameters, 138 s | 82.0% (34.5% where there is a multiply) | 84.7% | n/a |
| Blind chain, as designed, 360 s | 92.3% | 83.4% | 70.6% |
| Blind chain, four sets of numbers a question, 5 starts | 99.995–100% | 87.4–100% | 94.7–100% |
| Sighted chain, 181 s | 95.5% | 88.3% | 52.3% |

Against the criteria stated beforehand: **yes, after one change to the training.**
On trained kinds every start is over 99%, and the second step uses the first step's
result on every question. The plain model is below 50% where there is a
multiplication.

- **As designed it stalled at 92%.** Every kind of question with a numeric answer was
  learned exactly as spelled out, held-out kinds included. Every failure had a yes/no
  answer. A yes/no answer is matched by many wrong routes about half the time, and
  the model settled on those.
- **The change:** each training question is asked with four different sets of
  numbers, and a route counts only if it is right for all four. Still answers only.
  This was not in the design. With it the first start was at 100% on everything by
  step 250.
- **Held-out kinds** were at or above my 90% guess on four starts of five (100, 100,
  95.0, 92.8, 87.4). The misses are whole kinds routed wrongly, all with a yes/no
  answer.
- **"Right another way" (0 to 5%)** is mostly routes that agree with the spelled-out
  one except on rare values, such as `(b < a)` then `c < U` for `(a < b) < c`. Four
  random sets of numbers do not rule those out. One start got 1 question in 20,000
  wrong for this reason.
- **The sighted model** again goes its own way: it uses the first result on 83% of
  questions and the spelled-out route on half.
- The first start ran 3,000 steps and the other four 1,000.

## What this does and does not show

**Shows:** a result computed in the layers can be an operand of another computation
in the layers, exactly, with no token between; and a small model can learn to arrange
that from answers alone.

**Does not show:**

- **Longer chains.** Both steps are chosen at once and every route is tried. That
  does not scale past two or three steps.
- **A model that sees the numbers and still routes cleanly.** The clean result is
  the blind one.
- **A new learning method.** Learning a short program from answers by summing over
  the programs that work, and checking each on several inputs, are established
  ideas.
- **Anything about language or a real model.**

## Three operations in a row, routes found by search (`fiw/compose3.py`)

Added the same day. Four numbers, three operations, all five ways of bracketing:
2,560 kinds of question, 256 of them never trained on. The model is blind and makes
nine choices. One start, 1,500 steps, 347 s, 408,126 learned parameters.

| | Result |
|---|---|
| Trained kinds, 60,000 fresh questions | 98.5% right; 2,169 of 2,304 kinds with no error |
| Held-out kinds, 30,000 fresh questions | 98.9% right; 242 of 256 kinds with no error |
| Programs run a question, on 8 sets of numbers | 4,257,792 |
| Programs kept a question (right on all 8) | about 76,000 on average |

- **How routes are found.** Trying every route on the organ would be about 130
  million a question. Here programs are run with whole-number arithmetic, which the
  organ has been checked to equal, only in the two forms a three-step program can
  take (a chain, or two results combined), and one is kept only if it is right on
  all eight sets of numbers.
- **Hexaforth agrees.** For 400 questions, the expression run as a hexaforth program
  on the reference machine, the chain taking the spelled-out route, and the expected
  answer are all equal (`tests/test_compose3.py`).

### The search, fixed

A timed step showed where the time went: 87 ms in the search, 134 ms pushing
gradients through about 2 million kept programs, 3 ms making questions.

Results that agree on all eight sets are now merged, after the first step and after
the second, and their chances added. Each distinct result is carried forward once.

- Same loss and same gradients as trying every program (`tests/test_compose3.py`,
  to 1e-9).
- 21% of the programs are run. About 150 distinct first results from 288, about
  4,400 distinct second results from 29,952.
- A step went from 234 ms to 52 ms. With 128 questions a step instead of 32 it is
  95 ms, about ten times the questions a second.

Still not searched backward from the answer. Four steps would need that.

### The last 1%

With the faster search and four times the questions, the score was the same: 98.9%
trained, 99.1% held-out. So it was not a shortage of data. Broken down over 400,000
questions:

- Every error was in one family: `a < ( three numbers )`, with `lt` or `ult` as the
  outer operation. 144 of 2,304 kinds, each wrong 12% to 43% of the time. Every
  other kind: no errors.
- On those the model spent its second step copying `a` and compared `a` with a
  result of only two numbers. That is right on all eight sets about 4% of the time.
- It is a trap of this kind of training: a route gets strengthened in proportion to
  the chance the model already gives it, so a right route with almost no chance
  never grows.

The remedy is a known one (Guu et al. 2017): for the first half of training, working
routes the model gives little chance count for more (`--flat 0.5`), then the
weighting sharpens back to the plain one.

| Seed 1, 1,500 steps, 128 questions a step | Trained kinds | Held-out kinds | Kinds with no error | Seconds |
|---|---|---|---|---|
| Plain weighting | 98.85% | 99.13% | 2,171 of 2,304; 242 of 256 | 143 |
| Flat for the first half | 99.85% | 99.90% | 2,259 of 2,304; 249 of 256 | 140 |

One start. The few remaining errors were not broken down.

## Precision

| | Organ, 200,000 pairs, 8 operations | Adapter, 65,536 values |
|---|---|---|
| float64 | all exact | all exact |
| float32 | all exact | all exact |
| float16 | all wrong | 62,912 wrong |

The largest weight is 983,040. The full machine needs float64 because of its memory
lookups; the arithmetic alone does not. This is a sample at float32, not a proof.
