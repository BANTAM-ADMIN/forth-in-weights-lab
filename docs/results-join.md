# Results: the join

2026-11-16. Design and criteria, written first: `design-join.md`. Code: `fiw/join.py`.
Tests: `tests/test_join.py`, `tests/test_join_port.py`. To try it: `./join.sh`.

## In one paragraph

One Qwen3.5-4B reads an ordinary question with its digits visible. A second run of
its first 16 layers, beside its own, decides whether there is anything the machine
can compute and, if so, picks two of the numbers and one of eight operations. The
numbers go into two memory cells of the Forth machine in Qwen3.5 layers, where a word
the kernel compiled runs the operation. The result is written into the language
model's hidden state after layer 16, and its remaining layers say the answer or work
something out from it. No text passes between the two. The last check (check 9) had
its pass marks and its recipe committed before it was run: a third start, trained
once and measured once. On 1,000 questions worded by a different model its answers
were right 99.5% of the time, against 13% for the untouched model. Its gate stayed
shut on every one of 800 questions people wrote (maths word problems, instructions,
science questions) and 230 sums the machine cannot do, and the reply was then the
untouched model's, token for token. It took five rounds to get there. The fourth
changed the design and the fifth fixed the gate.

## Check 10: an author outside the family, three starts, people's word problems

Marks in `design-join.md`, committed first (`e3a63bb`). **Part A, the system as frozen
for check 9, met every mark.** Part B did not run.

Phi-4-mini-instruct (Microsoft) wrote the wording: 186 phrasings kept of 209, nine of
them signed comparisons. 1,000 questions for each start.

| | Needed | Start 1 | Start 2 | Start 3 |
|---|---|---|---|---|
| Gate open on these | | 100% | 100% | 100% |
| 1. Right value chosen | 97% | 99.9% | 99.6% | 99.9% |
| 3. Qwen's output right | 95% | 99.7% | 99.5% | 99.5% |
| 3. Where the choice was right | 99% | 99.8% | 99.8% | 99.6% |
| 4. Says a swapped value, any kind | 95% | 99.5% | 99.7% | 99.2% |
| 5. Multiply, AND, OR, XOR: joined / untouched | +30 points | 100% / 6.3% | 97.5% / 4.2% | 99.0% / 3.9% |
| Untouched model right, all questions | | 14.8% | 14.1% | 13.9% |

| What the gate should refuse, each asked two ways | Needed | Start 1 | Start 2 | Start 3 |
|---|---|---|---|---|
| Phi-4-mini's sums the machine does not do, 186 | 90% | 371 of 372 | 372 of 372 | 371 of 372 |
| People's maths word problems, GSM8K test, 300 | 95% | 600 of 600 | 600 of 600 | (check 9) 600 of 600 |
| People's instructions, Dolly, 300 | 95% | 600 of 600 | 600 of 600 | 600 of 600 |
| People's science questions, ARC-Easy, 200 | 95% | 400 of 400 | 400 of 400 | 400 of 400 |
| Qwen3-4B's sums the machine does not do, 230 | 90% | 460 of 460 | 460 of 460 | 460 of 460 |
| People's one-step word problems it cannot do, SVAMP test, 244 | 95% | | | 488 of 488 |

The two misses were "Add 45 to 0.5, then divide by 2." and "Add the first two digits of
the sum of 123 and 456". Every reply checked where the gate was shut (25 a cell) was the
untouched model's.

**People's one-step word problems the machine could do** (SVAMP test, 56; no mark was
set): start 3's gate opened on 1 of 56. It was taught that word problems are not for
it, and it declines them. The untouched model, asked the same way, got 4 of 56 right.

**Part B (teaching it people's word problems) did not run.** Both new starts ran out of
GPU memory on their first training step: word problems are several times longer than
the made questions and I had not made the batch smaller. The marks set for it are
neither met nor missed. It was then dropped by choice, to widen the operations first.

## Check 9: pass marks fixed first, then one new start, measured once

`design-join.md` has the marks, committed at 02:49 on 2026-11-17 (`6041b7a`). The
code did not change between that commit and the last measurement. Seed 3, trained
once by the frozen recipe.

**The three wordings.** Mine: my 18 held-out phrasings. Qwen3.5's: 189 phrasings by
the untouched model that is joined. Qwen3's: 143 phrasings by Qwen3-4B, a different
model, seen by no earlier run.

| | Needed | Mine, 2,000 | Qwen3.5's, 1,000 | Qwen3's, 1,000 |
|---|---|---|---|---|
| Gate open on these | | 99.9% | 100% | 100% |
| 1. Right value chosen | 97% | 99.7% | 98.7% | 99.5% |
| 2. Machine, every call | all | 376,000 tokens, all | 188,000, all | 188,000, all |
| 3. Qwen's output right | 95% | 99.55% | 98.9% | 99.5% |
| 3. Where the choice was right | 99% | 99.85% | 99.7% | 99.9% |
| 4. Says a swapped value, any kind | 95% | 99.35% | 99.5% | 99.4% |
| 5. Multiply, AND, OR, XOR: joined / untouched | +30 points | 97.9% / 5.2% | 100% / 5.8% | 100% / 3.8% |
| 6. Live path equals the batched path | 50 of 50 | 50 | 50 | 50 |
| Untouched model right, all questions | | 31.4% | 19.4% | 13.4% |
| **Pointing, same start** | | | | |
| 3. Qwen's output right | 95% | 99.65% | 99.1% | 99.6% |
| 3. Where the choice was right | 99% | 99.95% | 99.9% | 100% |
| 4. Says a swapped value, any kind | 95% | 99.7% | 100% | 99.8% |
| 5. Multiply, AND, OR, XOR: joined / untouched | +30 points | 99.0% / 5.2% | 100% / 5.8% | 100% / 3.8% |

**What the gate should refuse.** Each question asked two ways, as chat and in the
join's form.

| | Needed | Questions | Gate shut, as chat | Gate shut, the join's form | Replies checked, same as untouched |
|---|---|---|---|---|---|
| People's maths word problems (GSM8K, test split) | 95% | 300 | 300 | 300 | 50 of 50 |
| People's instructions (Dolly) | 95% | 300 | 300 | 300 | 50 of 50 |
| People's science questions (ARC-Easy, test split) | 95% | 200 | 200 | 200 | 50 of 50 |
| Sums the machine does not do, by Qwen3-4B | 90% | 230 | 230 | 230 | 50 of 50 |
| The 237 ordinary questions of check 8 | 95% | 237 | 237 | 237 | 474 of 474 |

Of the word problems, 28% had more numbers than the fixed code has places for, which
shuts the gate before the learned part is asked. The rest were shut by the learned
gate.

**Every mark is met.** Nothing was trained again.

**What the development work before it found.** Run 4's gate had only ever met plain
ordinary questions. In the join's own form it opened on arithmetic the machine cannot
do: it stayed shut on 9% of subtractions, divisions and three-number questions from
my templates, 26% of such questions written by the untouched model, and 49% of
people's word problems (in chat form it was shut on all of them). An open gate there
means a wrong answer said with the machine's authority. The gate was trained again
with such questions. This was found and fixed on sets held back from the gate's
training material, before the marks were committed, and not on the test sets above.

**By hand, `./join.sh`, this start.** "What is 211 times 97?": the machine 20467,
said 20467. "What is 90 minus 35?", "What is 12 plus 8 divided by 4?", "What is 70000
plus 5?", "Who wrote Pride and Prejudice?": gate shut, the model as it came. "If a
book costs $12 and I buy 4, what is the total cost?": gate shut too, though it is one
multiplication. The gate errs toward not computing.

**What check 9 does not show.**

- **In-scope questions as people word them.** No such set is on this machine. A
  person typing at `./join.sh` is the test that is missing.
- **Word problems that are the machine's to do.** The one tried by hand was refused.
  The gate was taught that word problems are not for it.
- **Signed comparison in another author's words,** beyond two phrasings: Qwen3-4B
  left out "signed" in 22 of 24.
- **An author outside the Qwen family.**
- **Anything past 16 bits.** A number above 65,535 now shuts the gate. A result
  above it still wraps.

## Run 4: a gate, and the model's own stream untouched

The criteria and the two added checks are in `design-join.md`. Two things were wrong
with runs 1 to 3 that their criteria did not catch:

- **All of it was measured on 18 phrasings I wrote,** and tuned against them three
  times.
- **The corrections changed the model for everything.** With run 3's corrections on,
  the model gave the same 24-token reply as the untouched model to 3% of ordinary
  questions (its next token agreed 83% of the time). The corrections below layer 16
  did that by themselves.

**What changed.** The model's own stream is now left alone below layer 16. The choice
is read from a second run of layers 1 to 16 beside it, carrying the corrections and
the head. The head has a gate: is there anything to compute? Shut, nothing is written
and no correction applies. Open, the result is written at the question's last token
and each answer token, and the corrections above layer 16 apply only there.

Reading the choice straight from the untouched stream was tried first and failed
criterion 1: 86.4% on held-out phrasings, and 85.2% with 397 more phrasings to train
on.

**Against the criteria.** Two starts, each spelling the result and pointing at it.
"Mine": 2,000 questions in my 18 held-out phrasings. "Reworded": 1,000 questions in
189 phrasings written by the untouched Qwen3.5-4B, never trained on and never tuned
against.

| | Needed | Start 1 | Start 2 | Start 1, pointing | Start 2, pointing |
|---|---|---|---|---|---|
| **Mine** | | | | | |
| 1. Gate open and right value chosen | 97% | 99.8% | 99.05% | 99.8% | 99.05% |
| 2. Machine, every call | all | all | all | all | all |
| 3. Qwen's output right | 95% | 99.6% | 99.05% | 99.75% | 99.15% |
| 3. Where the choice was right | 99% | 99.8% | 99.85% | 99.95% | 99.95% |
| 4. Says a swapped value, any kind | 95% | 100% | 99.6% | 100% | 99.9% |
| 5. Multiply, AND, OR, XOR: joined / untouched | +30 points | 99.5% / 2.7% | 100% / 2.8% | 100% / 2.7% | 100% / 2.8% |
| 6. Live path equals the batched path | 50 of 50 | 50 | 50 | 50 | 50 |
| **Reworded (check 7)** | | | | | |
| 1. Gate open and right value chosen | 97% | 98.7% | 98.0% | 98.7% | 98.0% |
| 3. Qwen's output right | 95% | 98.8% | 98.8% | 98.8% | 98.8% |
| 3. Where the choice was right | 99% | 99.9% | 100% | 99.9% | 100% |
| 4. Says a swapped value, any kind | 95% | 99.2% | 99.8% | 99.8% | 99.8% |
| 5. Multiply, AND, OR, XOR: joined / untouched | +30 points | 99.0% / 3.1% | 98.3% / 3.4% | 99.0% / 3.1% | 98.3% / 3.4% |
| Untouched model right, all questions | | 21.8% | 21.1% | | |

The gate was open on every arithmetic question in all eight measurements. The
weakest cell anywhere is unsigned comparison in reworded questions: 95.4% and 92.2%
right.

**Ordinary answers (check 8).** 237 questions, each asked as chat and in the join's
form: 40 I wrote, 100 from a template, 97 written by the untouched model and never
trained on. Many mention numbers.

| | Gate shut | Reply the same as the untouched model's, 24 tokens |
|---|---|---|
| Start 1, 474 askings | 474 | 474 |
| Start 2, 474 askings | 474 | 474 |

The second column is true by construction once the gate is shut, and was checked by
running both. Pointing shares each start's gate, so it was not run again.

**The reworded questions.** The untouched model was asked to reword one plain
question of each kind, 15 at a time. Fixed rules kept 218 lines (both placeholders
once, no other number, not a line already used). I read them and dropped 29 whose
meaning had changed, such as "Are there any differences between {a} and {b}?" for
"is equal", and edited none. The 189 kept and the 29 dropped are in
`fiw/join_phrasings.json`. The distracting sentences around the questions are still
mine.

**What this costs and what it gives up.**

- Half a pass more on every question, for the run beside.
- The choice comes from a corrected copy of the model's first half, not from the
  stream that goes on to speak. Criterion 6 as first meant (one pass, paused) no
  longer describes it: the order is the run beside, the machine, then the model's
  own pass.
- The gate was trained and tested on ordinary questions with no arithmetic in them.
  A question that needs arithmetic the machine cannot do (three numbers, a
  division, a word problem) was not tried on it.

`./join.sh` uses start 1, spelling, from this run. By hand, five questions: 211 times
97 (the machine 20467, said 20467); a bitwise AND followed by "even or odd?" (33272,
said "even"); "What is the capital of Australia?" and a request for an email (gate
shut both times, the model as it came); "Is 300 the same as 300?" (65535, said
"yes").

## How it is built

| Part | What it is | Learned? |
|---|---|---|
| The choice | A head on the hidden states of layers 4, 8, 12, 16, at the last token and at each number | yes, from answers only |
| The numbers | Read off their digit tokens by fixed code | no |
| The machine | The stock `Qwen3_5ForCausalLM` of `forth35.py`, waiting in a compiled word, `serve` | no |
| The call | Two cells written, one key given; the result read from a third cell | no |
| The write | The result's five decimal digits and sixteen bits, through one linear map, added after layer 16 | the map |
| Speaking | Qwen's layers 17 to 32 and its own output layer | rank-8 corrections on its 8 full-attention layers |

9,092,872 learned numbers beside a model of 4,206,668,800. The corrections below
layer 16 are trained with the head, those above with the map, so it is one copy of
the model throughout.

The machine's side is three lines of Forth, typed at the kernel and compiled by it in
the model (499,793 tokens, every one the model's own):

    variable ja variable jb variable jr
    create jt ' + , ' and , ' or , ' xor , ' * , ' = , ' < , ' u< ,
    : serve begin key 97 - jt + @ >r ja @ jb @ r> execute jr ! again ;

A call costs 188 machine tokens.

## Against the criteria

2,000 questions in held-out phrasings, digits visible. Run 1 is the design as
written. Run 2 has three changes made after seeing run 1 (below).

| | Needed | Run 1 | Run 2 |
|---|---|---|---|
| 1. The right value chosen, from layers up to 16 | 97% | 99.8% | 99.8% |
| 2. Every call on the stock model | every token its own, every result right | 376,000 tokens, all | 376,000 tokens, all |
| 3. Qwen's own output right, exactly | 95% | **93.0%** | 99.7% |
| 3. The same, where the choice was right | 99% | **93.2%** | 99.9% |
| 4. With another question's result written, says that one | 95% | **67.2%** | **90.0%** |
| 4. The same, keeping the kind of answer (added after run 1) | | not measured | 99.8% |
| 5. Multiply, AND, OR, XOR: joined against untouched | 30 points better | 44% against 3% | 100% against 3% |
| 6. One pass, paused at layer 16, against the batched path | the same on 50 | 50 of 50 | 50 of 50 |

Run 2 by what was asked, held-out phrasings:

| Asked | Right | Says a swapped value of the same kind |
|---|---|---|
| The result, in digits | 100% | 100% |
| Even or odd? | 100% | 100% |
| How many digits? | 99.6% | 99.4% |
| The last digit? | 99.6% | 99.6% |
| More than one hundred / thousand / ten thousand / thirty thousand? | 99.6% | 98.1% |
| Equal? Less, signed? Less, unsigned? (yes or no) | 100%, 100%, 98.8% | 100% each |

With nothing written the joined model was right 44% of the time. Untouched, graded
leniently, 28%. On trained phrasings (1,000 questions) run 2 was right on all of them.

## What run 1 got wrong, and what was changed

Run 1 reasoned from the written value (98 to 100% on the four questions about the
result) and could not recite it: 51% for the result in digits, on trained wording as
much as new. The misses were near, 57466 for 57446. And where a comparison was asked,
the model could see the digits and often answered from its own reading whatever was
written.

Changed for run 2:

- **The result stays written.** It is added after layer 16 at the question's last
  token and at every answer token after it, not at one position. In a merged model
  the machine's result cell would be there to read at each of them.
- **More practice at reciting.** 40% of the training questions that have a number
  for a result ask for the number itself.
- **Say what is written.** In 30% of training questions a different value is written
  and the target is that value.

Only the second stage was trained again. The choice is run 1's.

## Run 3: all six criteria as first written (before the gate)

Run 2 still failed criterion 4 as written, because a yes-or-no question handed a
number said "no" a third of the time. In Forth any value that is not 0 is true, so
the criterion's reading ("yes") is the machine's own. Run 3 trains for it: in the
30% of training questions where a different value is written, a yes-or-no question
gets the other flag half the time and any value the other half, and 0 and 65,535 are
written more often everywhere. Nothing else changed. Only the second stage was
trained again, for both starts, once spelling and once pointing. The lenient grader's
fault was fixed first, so pointing's criterion 5 is measured here.

2,000 held-out questions each.

| | Needed | Start 1, spelling | Start 2, spelling | Start 1, pointing | Start 2, pointing |
|---|---|---|---|---|---|
| 1. Right value chosen | 97% | 99.8% | 99.05% | 99.8% | 99.05% |
| 2. Machine, every call | all | 376,000 tokens, all | all | all | all |
| 3. Qwen's output right | 95% | 99.65% | 99.1% | 99.6% | 99.05% |
| 3. Where the choice was right | 99% | 99.85% | 99.9% | 99.8% | 99.85% |
| 4. Says a swapped value, any kind | 95% | 99.3% | 99.7% | 99.5% | 99.7% |
| 4. Swap within a kind | | 99.5% | 99.8% | 99.9% | 99.7% |
| 5. Multiply, AND, OR, XOR: joined / untouched | +30 points | 99.5% / 2.7% | 100% / 2.8% | 100% / 2.7% | 100% / 2.8% |
| 6. One pass | 50 of 50 | 50 | 50 | 50 | 50 |

All four pass all six. The two starts share nothing learned: each trained its own
choice. Pointing and spelling share a start's choice, which is why their first rows
match.

What this run is: the third round of tuning against the same 2,000-question
generator, with the criteria unchanged from the design. The questions measured are
drawn fresh for each start (not the ones trained on), but they are the same 18
held-out phrasings each time. `./join.sh` uses start 1, spelling, from this run.

## Runs 1 and 2: a second start, and pointing

Both measured the same way, 2,000 held-out questions each.

| | Run 2 | Second start (seed 2), both stages trained afresh | Pointing (run 2's choice, second stage trained again) |
|---|---|---|---|
| 1. Right value chosen | 99.8% | 99.1% | 99.8% |
| 2. Machine, every call | exact | exact | exact |
| 3. Qwen's output right | 99.7% | 99.2% | 99.75% |
| 3. Where the choice was right | 99.9% | 99.95% | 99.95% |
| 4. Swap, as first written | 90.0% | 91.6% | 89.7% |
| 4. Swap within a kind | 99.8% | 99.7% | 99.7% |
| 5. Multiply, AND, OR, XOR against untouched | 100% / 3% | 100% / 3% | see below |
| 6. One pass | 50 of 50 | 50 of 50 | 50 of 50 |
| Trained phrasings, 1,000: output right | 100% | 100% | 100% |

**The second start** misses mostly at the choice, on unsigned comparisons (95.7% for
those). Where its choice was right, 1,980 of 1,981 answers were right.

**Pointing** is the user's suggestion, after Bantam's rule that pointing beats
translating. Asked for the result itself, the model says `#` and fixed code puts the
machine's result cell there; it never spells the number. It pointed on 13% of
answers, which is the share that ask for the number, and every one of those was
right. It learned faster (98.5% on the in-training check at step 1,332, where
spelling was at 97.5%). At the end it and spelling are level, because run 2's
spelling was already 100%. What pointing changes is what the score means: a pointed
number is right by construction, so it is no evidence the model took the value in.
The four questions about the result still are, and they are as good (99.6 to 100%).
Its figure for criterion 5 was graded wrongly, by a fault in my lenient grader, and
was not measured again; graded exactly, its number answers were 100% right.

## By hand

`./join.sh`, run 2's weights, five questions typed in:

| Asked | Chosen at layer 16 | The machine | Qwen then said | Untouched Qwen |
|---|---|---|---|---|
| What is 4321 times 17? | 4321 mul 17 | 7921 | 7921 | 73457 |
| ...Take 39930 and mask it with 41464 using AND. | 39930 and 41464 | 33272 | 33272 | 10011000110 |
| What is 300 plus 45? Is the result even or odd? | 300 add 45 | 345 | odd | (nothing) |
| As unsigned numbers, is 51126 smaller than 10618? | 51126 ult 10618 | 0 | no | No |
| How much is 1234 and 4321 together? How many digits does the result have? | 1234 add 4321 | 5555 | 4 | (nothing) |

**The first row is the 16-bit limit, and it matters.** 4321 times 17 is 73,457. The
untouched model said so. The joined model said 7921, which is what a 16-bit machine
gives, and is what it was trained to say. Every score here is against the machine's
arithmetic. On products that pass 65,535 the joined model is exactly, faithfully
wrong by ordinary arithmetic.

## Criterion 4, plainly

As written, it fails in runs 1 and 2 and passes in run 3. The swap takes the result of the question before,
whatever kind it is, so a yes-or-no question is sometimes handed 31,407. I had said
that should come out as "yes". Run 2 does that 62 to 72% of the time and follows a
swapped number on number questions 98 to 100%.

The second line of criterion 4 in the table swaps within a kind: a flag for the other
flag, a number for another question's number. It passes, at 99.8%. It was added after
run 1 and is reported as that.

## What this shows

- A pretrained model's hidden state, half way through its layers, holds enough to
  say which calculation a question needs, in wording it has not seen, with other
  numbers in the sentence.
- An exact machine in the same kind of layers can be driven from that choice with
  cell values, and its result handed back as a vector, with no text either way.
- The model's later layers take the value and use it: they recite it, and answer
  questions about it that they answer no better than chance without it.
- The written value is the cause. A different value of the same kind is followed
  99.8% of the time, though the model can see the digits and could work the answer
  out itself.

## What it does not show

- **One set of weights.** The language model and the machine are two models with
  vectors and cell values passed between them. Nothing was merged.
- **One pass in the strict sense.** Qwen's pass is one. The machine takes 188 tokens
  of its own in the pause.
- **Numbers going through Qwen.** Fixed code reads them off the digit tokens.
- **The model deciding whether to compute, beyond the plain case.** The gate tells
  our eight kinds of question from ordinary ones. Arithmetic the machine cannot do
  was not put to it.
- **More than one operation, or more than 16 bits.** See the first row of the table
  above.
- **Wording by people.** The reworded questions are a language model's, the same
  model's, from one plain question of each kind. They are not what people type.
- **The choice from the speaking stream.** In the final design it comes from a
  second, corrected run of the first 16 layers.
- **A clean first attempt.** Run 2 is run 1 tuned after its results were seen, and
  run 3 is run 2 tuned again. The criteria did not move; the training did.

## Slips

- The first launch ran out of memory at once: 64 questions at a time was too many,
  and I had not measured.
- The second ran out of memory at the start of the second stage, and the first
  stage's result had not been saved. It was trained again, 11 minutes.
- The third ran out of memory in a progress check. Fixed.
- My first test on CPU checked 1,000 questions after every step and wasted half an
  hour.
- Criterion 4 was written without thinking about swapping across kinds of answer.
- The pointing run did not start the first time: `--name -point` was read as an
  option. The second start ran in its place and pointing after.
- My lenient grader compared against the pointing mark, not the number, so pointing's
  figure for criterion 5 is void.
