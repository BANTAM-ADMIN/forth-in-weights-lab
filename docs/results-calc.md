# Results: a wider machine for the join

2026-11-17. Design and marks, committed first: `design-calc.md`. Code: `fiw/calc.py`.
To try it: `./calc.sh`. One start. Stopped before every check was run, at the user's
word.

## In one paragraph

The join now reaches thirteen operations and answers in ordinary arithmetic: 4321
times 17 is 73,457, and 5 minus 9 is -4. On 2,000 questions in my held-out wording
its answers were right 98.85% of the time, where the untouched model was right 27%.
On 1,000 questions about the five new operations in wording Phi-4-mini wrote, which
nothing was trained on, 98.7% against 10%. It took two rounds. One mark is still
missed: handed short sums with small numbers that two other models had written
earlier, such as "Divide 72 by 9.", the gate stays shut on nearly half, and the model
answers those unaided. Four of the checks were not run in the second round.

## Against the marks

Round 1 is the design as committed. Round 2 has three changes made after round 1's
misses were seen (below). Start 1 only.

| | Needed | Round 1 | Round 2 |
|---|---|---|---|
| **My held-out wording, thirteen operations, 2,000** | | | |
| Gate open and right value chosen | 97% | **96.9%** | 98.8% |
| Every machine result | the arithmetic; every token the model's own | 1,662,587 tokens, all | 1,644,368 tokens, all |
| Qwen's output right | 95% | 97.2% | 98.85% |
| The same, where the choice was right | 99% | 99.7% | 99.85% |
| Says another question's result when that is written | 95% | 99.6% | 99.05% |
| Multiply, AND, OR, XOR, divide, remainder: joined / untouched | +30 points | 95.4% / 17.2% | 98.0% / 17.2% |
| **Other authors' subtraction, division and remainder lines, 53** | | | |
| Qwen's output right | 90% | **50.9%** | **54.7%** |
| The same, where the gate opened | | 27 of 27 | 29 of 29 |
| **The eight old operations in others' wording** | | | |
| Phi-4-mini's, 1,000: right value chosen / output right / swap | 97 / 95 / 95% | 99.7 / 99.0 / 99.4% | not run |
| Qwen3-4B's, 500: the same | 97 / 95 / 95% | 99.8 / 100 / 98.7% | not run |
| **What the gate should refuse** | | | |
| People's word problems, instructions, science questions (1,100), each asked two ways | 95% | 2,200 of 2,200 | not run |
| Other models' sums it still does not do (225 and 138), each asked two ways | 90% | 722 of 726 | not run |
| The 474 ordinary askings: shut, and the reply the untouched model's | 95% | 474 of 474 | not run |
| **Added for round 2: the five new operations in Phi-4-mini's wording, 1,000** | | | |
| Gate open and right value chosen / output right / swap | 97 / 95 / 95% | | 98.3 / 98.7 / 99.4% |

By operation in round 2, my wording, right value chosen: add 100%, AND 96.9%, OR
100%, XOR 100%, multiply 99.4%, equal 100%, less signed 100%, less unsigned 99.4%,
subtract 93.6%, divide 96.2%, remainder 99.4%, smaller 99.3%, larger 100%.

## What round 1 got wrong, and what was changed

- **The gate had been taught to refuse division.** A division that does not come out
  even is refused by fixed code, from the machine's own remainder. I had also left
  such questions among the examples the gate learns to refuse, which taught it to
  shy from the wording of division itself. They were taken out.
- **"What remains after dividing" was read as division** (19 of the misses), and one
  wording of AND picked up a number from the sentence beside it (18). More training
  wording for the five new operations was written, 22 lines, and the first stage ran
  5,000 steps for 4,000.
- **A fresh test.** That new wording was written after seeing which lines failed, so
  the 53 lines and my own held-out wording are no longer clean tests of round 2.
  Phi-4-mini wrote new wording for the five new operations; 68 lines passed the
  fixed rules, 18 were dropped on reading, 50 kept, none edited.

## The mark still missed

The 53 lines are short sums with small numbers, written by Qwen3-4B and Phi-4-mini
as examples of what the machine could not do, before it could. In round 2 the gate
opened on 29 and every one of those was answered right. It stayed shut on 24: 15 of
16 divisions, 7 of 25 subtractions, 2 of 12 remainders. Shut, the model answers as
it came, and for "Divide 72 by 9." it is usually right unaided. But the mark is
about the machine being used, and it is missed.

The likely cause, not tested: in training, a division has a divisor up to 300 and a
dividend up to 65,535, so its numbers are mostly large, while the refusals the gate
is shown ("What is 18 divided by 6 times 4?") are full of small numbers and the
words "divided by". The gate may have learned that small numbers with those words
mean a longer sum. Phi-4-mini's wording passes because the test fills it with the
same spread of numbers as training.

## What this shows

- The machine's side of the join widens by adding words to a table. The thirteen
  words are six lines of Forth, compiled by the kernel in the model: 1,497,847
  tokens, every one the model's own.
- With results at full width, the answers are ordinary arithmetic. A wide multiply
  is the kernel's own loop and costs 2,300 to 4,200 machine tokens.
- The model's hidden state tells thirteen operations apart about as well as it told
  eight, after a second round.

## What it does not show

- **More than one start,** or the second round's refusals, ordinary answers and old
  operations in others' wording. Round 1 passed those; round 2 changed the gate's
  training and they were not run again.
- **Small sums.** See above.
- **The five new operations as people word them.**
- Inputs past 65,535; more than one operation; word problems; one set of weights.
- That a pointed number proves anything: the model says `#` and fixed code fills it
  in. The questions about the result are the evidence that the value is taken in.

## Slips

- The uneven divisions left in the gate's refusals.
- The first build's shape fault, found by a short trial that also touched the test
  sets (no decision was taken from its scores).
- The second start was set going with round 1's faulty recipe before round 1 had
  been read; it was stopped before it trained.
