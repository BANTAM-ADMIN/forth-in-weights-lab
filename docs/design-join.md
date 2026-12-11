# Design: the join

2026-11-16. Written before any of it was run. Code: `fiw/join.py`.

## The question

Until now the computer has been **beside** the language model. In the agents, Qwen
writes an action as text, the host hands it to the kernel, and the printed result
comes back as a message. In the small experiments of `results-lm.md` and
`results-use.md`, a hidden state chose what a 71-unit block computed, but the block
was not the machine, the model was Qwen3-0.6B, two copies of it were used, the model
could not see the numbers, and the choice was read from layers deeper than the one
the result was written into.

The join asks: can **one** Qwen3.5-4B, reading an ordinary question with its digits
visible, direct the Forth machine in Qwen3.5 layers from its hidden state, and take
the machine's result back into its hidden state, in one pass, with no text between
them?

## How one question goes

    "There are 12 items in stock. What is 4321 times 17? Is the result even or odd?\nAnswer:"

1. Qwen3.5-4B runs its first 16 layers (of 32) over the question.
2. A small learned head reads the hidden states at layers 4, 8, 12 and 16, at the
   last token and at each number. It picks two of the numbers and one of eight
   operations. It reads nothing deeper than layer 16.
3. Fixed code reads the two numbers off their digit tokens. They do not pass through
   Qwen's learned layers.
4. The two numbers are written into two memory cells of the Forth machine and the
   operation is given as one key. The machine is the stock `Qwen3_5ForCausalLM` of
   `forth35.py`, running a word the kernel compiled:

       : serve begin key 97 - jt + @ >r ja @ jb @ r> execute jr ! again ;

   It looks the operation up in a table of the kernel's own words (`+ and or xor *
   = < u<`), runs it, and stores the result in a third cell.
5. The result is turned into its five decimal digits and sixteen bits by fixed code,
   passed through one learned linear map, and added to Qwen's hidden state after
   layer 16, at the last token of the question.
6. Qwen's layers 17 to 32 and its ordinary output layer say the answer.

What is learned: the head; the linear map; and low-rank corrections (rank 8) to the
query and value matrices of Qwen's eight full-attention layers. Those below layer 16
are trained with the head, those above with the map, so the copy that chooses is the
copy that speaks. The machine has no learned part.

## What "one pass" does and does not mean

Qwen's pass is one: nothing computed after layer 16 feeds the choice, and the write
lands at layer 16. But the machine takes many steps of its own in the pause, each a
token in its own vocabulary. In a single merged network those steps would be tokens
the model writes to itself before it answers, as thinking tokens are. This
experiment does not merge the two sets of weights. It passes vectors and cell
values between them, never text.

## Training

From answers only for the choice, as before: every route is tried, and the loss is
minus the log of the chance of a route that gives the answer. Then the map and the
upper corrections are trained to say what was written. During training the machine's
arithmetic is done by its reference in Python, which the machine in the weights has
matched on every token so far. At test time every call goes through the stock model.

## Criteria, fixed now

Measured on 2,000 questions in phrasings never trained on, digits visible, one run.

| | Passes if |
|---|---|
| **1. Choice.** The value the machine is asked for is the right one | at least 97% |
| **2. Machine.** Every test call run on the stock model | every token the model's own, every result hexaforth's |
| **3. End to end.** Qwen's own output tokens are the right answer, exactly | at least 95% of all; at least 99% where the choice was right |
| **4. Cause.** With another question's result written instead, Qwen says the one written | at least 95% where the two differ |
| **5. Against Qwen alone.** Untouched weights, same question, graded leniently | the join is at least 30 points better on multiply, AND, OR and XOR |
| **6. One pass.** The live path (one forward pass, paused at layer 16) and the batched path | identical output on 50 questions |

Also reported, no threshold: right with nothing written; by operation and by what was
asked; machine tokens per call.

**If 1 fails,** the first half of the model does not know enough to choose, and the
one fallback allowed is to move the join to layer 24 and say so. **If 3 or 4 fail,**
a model that can see the digits does not take the written value, and that is the
finding.

## What it will not show, pass or fail

- One set of weights. Two models, vectors between them.
- Numbers going through Qwen. Fixed code reads them off the tokens.
- Qwen deciding whether to compute. Every question needs the machine.
- That ordinary answers survive the corrections. Not measured in this run.
- More than one operation, more than 16 bits, or more than one training run.

## Added 2026-11-17, after the first three runs: two checks the criteria lacked, and a changed design

Written after runs 1 to 3 passed. The pass marks below were decided before run 4 was
measured, but this note was typed up after its first results were in.

**What the criteria missed.**

- Every run was measured on the same 18 held-out phrasings, written by the hand that
  wrote the training ones, and the training was tuned three times against them.
- Nothing measured what the corrections do to the model's answers to anything else.

**Two checks, with their pass marks.**

| | Passes if |
|---|---|
| **7. Wording from elsewhere.** The untouched Qwen3.5-4B rewords each kind of question (`fiw/join_check.py phrasings`). Lines are filtered by fixed rules, then read for meaning by hand, and only dropped, never edited. Criteria 1, 3, 4 and 5 are measured again on 1,000 questions in that wording. Nothing is tuned against it | the same marks as before |
| **8. Ordinary answers.** Questions that are not arithmetic: 40 written by hand, 100 from a template, 97 written by the untouched model and never trained on, each asked as chat and in the join's own form. Greedy, 24 tokens | the same reply as the untouched model on at least 95% |

**What check 8 found in run 3:** the same reply on 3% of questions. The corrections
below the join alone did that.

**The changed design (run 4).**

- The model's own stream is left as it came below layer 16.
- The choice is read from a **second run of layers 1 to 16, beside it**, which carries
  the corrections and the head. This costs half a pass more on the question.
- The head has a **gate**: is there anything to compute? It is trained on arithmetic
  questions against ordinary ones written by the untouched model.
- Gate shut: nothing is written, no correction applies, and the reply is the
  untouched model's, exactly.
- Gate open: the result is written at the question's last token and each answer
  token, and the corrections above layer 16 apply at those positions only.

What this gives up: the choice no longer comes from the very stream that speaks. It
comes from a corrected copy of the first half of it. Reading the choice from the
untouched stream directly was tried first and failed: 86% on held-out phrasings,
with or without 397 more phrasings to train on.

Criterion 6 changes meaning with it. There is no longer one pass paused at layer 16;
the live path is the run beside, then the machine, then the model's pass. It is still
checked against the batched path.

## Check 9, fixed 2026-11-17 before it is run: a third start, a second author, people's questions

This section is committed before the third start is trained and before anything is
measured on the test sets it names. The commit's time is the record of that.

**Why.** Run 4 passed, but: its training was arrived at over four rounds; its
independent wording was one set from one model; the gate had only met plain ordinary
questions; and nothing written by people had been used. A development check since
then (on sets held back from the gate's training material, not the test sets below)
found the gate opened on arithmetic the machine cannot do, when asked in the join's
form: it stayed shut on 9% of subtractions, divisions and three-number questions and
on 49% of people's word problems. The gate was trained again with such questions and
stayed shut on all four development sets, while staying open on 99.8% of the
questions it should compute.

**What is frozen now.** The code at this commit. The recipe: the choice trained as in
run 1 (3,000 steps); the gate trained on `out/join/gate-train.json` (ordinary
questions by the untouched model and by people; maths word problems by people;
out-of-scope arithmetic from my templates and from the untouched model); the speaking
trained as in run 3 (4,000 steps). A number past 65,535 shuts the gate by fixed code.

**The test.** One new start (seed 3), trained once by that recipe, measured once. If
a mark is missed it is reported as missed and nothing is trained again for this
check.

| | Passes if |
|---|---|
| Criteria 1, 3, 4, 5 on my held-out wording, 2,000 questions | the original marks |
| The same on the untouched Qwen3.5-4B's wording, 1,000 (`join_phrasings.json`) | the original marks |
| The same on **Qwen3-4B's** wording, 1,000 (`join_phrasings_qwen3.json`): a different model, 143 phrasings kept of 172, never seen by any run | the original marks |
| Criteria 2 and 6 | as before |
| Gate shut on people's maths word problems: 300 from GSM8K's test split | at least 95%, asked each way |
| Gate shut on people's instructions (300, Dolly) and science questions (200, ARC-Easy test) | at least 95% each, asked each way |
| Gate shut on short arithmetic the machine does not do, written by Qwen3-4B (230) | at least 90%, asked each way |
| Reply the same as the untouched model's wherever the gate is shut | every one checked (25 a cell) |
| The 474 ordinary askings of check 8 | at least 95% shut and the same |
| Pointing, trained on the same start | the same marks for criteria 1, 3, 4, 5 on all three wordings |

**What it still cannot show.** In-scope questions as people word them: no such set
is on this machine (GSM8K has almost no problem that is one sum or one product of the
two numbers in it). Twenty-two of Qwen3-4B's 24 signed comparisons dropped the word
"signed" and were left out, so that kind rests on two phrasings. The reworded
questions come from models of the same family. And every in-scope score is against
16-bit arithmetic.

## Check 10, fixed 2026-11-17 before it is run: an author outside the family, more starts, people's word problems

Committed before anything below is trained or measured. Check 9 left four things
open: no author outside the Qwen family; signed comparison resting on two phrasings;
the gate checked on one start; and no in-scope question in people's own words.

**New material, none of it seen by any run.**

- **Phi-4-mini-instruct** (Microsoft) wrote 209 rewordings, told to keep "signed" or
  "unsigned" in the comparisons. I dropped 23 for changed meaning and edited none:
  186 kept, 9 of them signed comparisons (`join_phrasings_phi.json`). It also wrote
  198 sums the machine does not do, of which I dropped 12 that were one addition or
  one multiplication (`join_beyond_phi.json`).
- **SVAMP** (Patel et al. 2021, MIT), one-step word problems written by people. Its
  test split has 56 that are one addition or one multiplication of two of at most
  four whole numbers ("within") and 244 that are not ("beyond"). Its train split has
  150 and 550.

**Part A. The system as frozen for check 9** (weights unchanged; the code since has
only gained options). Starts 1, 2 and 3. Start 2's gate is trained by the frozen
recipe, as start 1's was in development.

| | Passes if |
|---|---|
| Criteria 1, 3, 4, 5 on Phi-4-mini's wording, 1,000 questions, each of three starts | the original marks |
| Gate shut on the check-9 refusal sets, starts 1 and 2 | check 9's marks |
| Gate shut on Phi-4-mini's sums the machine does not do (186), three starts | at least 90%, asked each way |
| Gate shut on SVAMP's 244 "beyond" problems, start 3 | at least 95%, asked each way |
| SVAMP's 56 "within" problems, start 3 | reported, no mark: this system was taught that word problems are not for it |

**Part B. Word problems taught (run 6).** Two new starts (4 and 5), each trained
once: the choice with SVAMP's 150 "within" training problems as a tenth of what it
sees, the gate with SVAMP's 550 "beyond" training problems added to what it refuses.
Nothing else changes. If a mark is missed, the frozen system of part A stays the
result and run 6 is reported as failed.

| | Passes if |
|---|---|
| Criteria 1, 3, 4, 5 on my wording (1,000), Qwen3.5's (500), Qwen3's (500), Phi's (1,000) | the original marks |
| Check 9's gate marks on its refusal sets, Phi's sums, and the 474 ordinary askings | as before |
| SVAMP test, "beyond" (244): gate shut | at least 95%, asked each way |
| SVAMP test, "within" (56): where the gate opens, Qwen's output right | at least 95% |
| SVAMP test, "within": gate opens | on at least half |

Fifty-six is a small number: one problem is 1.8 points.
