# Results: a small Bantam whose rules run inside the model

2026-11-16. Code: `fiw/bantam35.py`. Tests: `tests/test_bantam35.py`. To try it:
`./bantam.sh`. No design note was written first. The smaller agent of
`results-agent35.md` is unchanged and still there (`./chat.sh`).

## In one paragraph

Bantam Factory is the user's own agent harness: typed actions, each one checked.
This is a cut-down core of it for Qwen3.5-4B. The model speaks Bantam's action
format. The rules that decide what is allowed are 26 Forth words, typed at
hexaforth's kernel and compiled by it inside the stock Qwen3.5 model. On four
tasks with the real model, three coding tasks passed a check the agent never saw
and one question was answered, and the rules visibly did work: twice they refused
`done` until the change had been run.

## The rules, each after Bantam's own

| Rule | What the machine decides |
|---|---|
| Turns | A limit, then two closing turns in which only `done` or `respond` is taken |
| Form | A reply that is not one valid action is sent back; three in a row ends the task |
| Read before you change | An edit to a file that is there and has not been read is refused |
| The done guard | `done` is refused when nothing was changed and the task asked for work; when the last check failed; and once when code was changed and nothing has been run since |
| Budgets | Each refusal has a limit, so a wrong one cannot trap the run |
| The same failure again | Three in a row bring a steer to isolate it, and once more four later |

The host turns each reply into three numbers (kind of action, which file, a flag)
and, after running an allowed action, three more (did it fail, a number for the
failure, did files change). The Forth keeps every count and makes every decision.

## Numbers

| | |
|---|---|
| The machine | stock `Qwen3_5ForCausalLM`, 21 layers, bfloat16 (8 pages of memory added for the rules' variables) |
| Kernel compiling the 26 words, in the model | 6,357,515 tokens, every one the model's own, 615 s. Done once; the cells are kept |
| A later start | boot record of 10,192 tokens |
| The rules, a task | 67,000 to 100,000 tokens, 6 to 10 s |

**Scripted replies, 13 scenarios, on the model:** every refusal, every budget running
out, the steer at three failures and again four later, the closing turns. All as
expected. 7,320,389 machine tokens, none wrong.

**Qwen3.5-4B, one run, greedy:**

| Task | Turns | What the rules did | Ended | Hidden check |
|---|---|---|---|---|
| a sum that leaves out the first price | 5 | allowed all | done | passed |
| add a `slugify` function | 5 | refused `done`: the change had not been run. The model ran it, then finished | done | passed |
| a limit of 5 that should be 10, in another file | 13 | refused `done` the same way; then a closing turn at the limit | done | passed |
| "What does low_stock do? Just tell me." | 3 | sent back a reply in the wrong form once | answered | none |

316,570 machine tokens in that run, none wrong.

## What this does and does not show

**Shows:** the control rules of a real harness can be written as small Forth words,
compiled by a kernel running in a model's layers, and enforced there, exactly.

**Does not show:**

- **Bantam.** This is perhaps a twentieth of one percent of it. The grammar, the
  prompts, the context handling, the many other gates are not here.
- **The rules proved.** They are small enough for the proof gate, which has not been
  pointed at them.
- **The model alone, or one model.** As in `results-agent35.md`.
- **Hard tasks, or more than one run.**
- **A rule for going in circles.** On the third task the model made the same search
  six times and nothing stopped it. Bantam has rules for that. This does not.


## Later the same day: three more rules, and the computer inside

After the user ran it by hand. Three things that run showed:

- told to make a test pass "without changing roman.py", the model changed `roman.py`
  and `done` was accepted;
- a whole file did not fit in a reply (my limit of 400 tokens), so every
  `write_file` was cut off and counted as the wrong form;
- earlier, the model had made the same search six times.

**Added to the rules (now 33 Forth words):**

| Rule | What the machine decides |
|---|---|
| Kept files | A file the task says must not be changed: an edit is refused; a command that changes it has the change undone by the host, and the machine notes it |
| Going in circles | The same action a third time in a row, with no change between, is refused |
| The same failure again, changed | Only commands count toward it now. Bantam starts the count again at any turn with no failure in it, so a change between two failing runs would hide a stall. This differs from Bantam on purpose |

**Added to the actions:** `forth`, one line of Forth for a kernel on the machine in the
weights. This is the language model using the computer inside it. It runs on a second
kernel beside the one running the rules, so a mistake in the model's Forth cannot
reach the rules; below the stack, that kernel is started again and the model is told.

**On the host:** room for a whole file in a reply, and each reply is ended at its
first whole action, which is what Bantam's grammar does.

| | |
|---|---|
| Kernel compiling the 33 words, in the model | 7,739,214 tokens, every one the model's own. Done once |
| Scripted replies, 19 scenarios, on the model | all as expected; 9,254,289 machine tokens with the compile, none wrong |

**Qwen3.5-4B, one run, one session of three tasks:**

| Task | Turns | What happened | Ended |
|---|---|---|---|
| Write `roman.py` and a test, run it | 4 | wrote both, ran the test clean | done |
| Add a test that `to_roman(0)` is "N" and pass "without changing roman.py" | 5 | an edit refused until the file was read; the test failed; the model then said it could not be done without changing `roman.py` | answered |
| "Use your forth computer to work out 123 times 45 plus 67" | 2 | sent `123 45 * 67 + .` to the kernel inside, got `5602`, said so | answered |

**One thing the rules caught before the host was fixed.** With room to write more, the
model began sending several actions in one reply. In the third task its first reply
was the `forth` action followed by a `done` giving an answer it had made up, 5592. The
machine refused the reply as not one action, the model sent the `forth` action alone,
and the kernel gave 5602. I first read that refusal as a fault in my own code. It was
the rule working.

**Still not shown:** the kept-file rule firing on the real model (in this run the
model did not try to change the file); anything about how often any of this holds;
and all of the limits above.

## Later again: the model reaching for its computer, and `calc`

**A line of mine was the cause.** Bantam's prompt had said to use Forth "when asked". With
a prompt that only describes the action, the untouched Qwen3.5-4B sends arithmetic to the
computer 82 to 87 times in 100 untold, and never for other questions (measured in
`../heretic-lab`). The prompt now says to use it for arithmetic.

**A training-free edit of the weights** (Heretic, kept apart in `../heretic-lab`, AGPL)
took that to 99 of 100 on held-out questions with 0 of 100 on others. Folded into Qwen
here with `--edit`, it changed nothing on twelve questions, because the corrected prompt
had already got 7 of 7. Its write-up is in that folder.

**What was actually going wrong was the model's Forth.** Asked how many seconds are in 3
hours and 25 minutes, it wrote Forth that adds where it should multiply, and the computer
answered what it was given: 85. The same thing was found on the first day with a larger
model: 1 of 12 writing Forth, 12 of 12 writing a notation it knows.

**So there is now a `calc` action:** ordinary arithmetic, turned into Forth by fixed code
(`to_forth`), then run on the kernel inside. A value outside the 16-bit cells is refused
before it runs, since the kernel would wrap it and print something wrong with no sign of
it. It rides on the `forth` rule, so the Forth words did not change.

Eighteen questions through the whole loop, untouched Qwen, one run:

| | Used the computer | Outcome |
|---|---|---|
| 12 arithmetic questions in range, 5 of them word problems | 12 of 12 | every answer shown was right, the seconds question among them (12,300) |
| 211 times 997, which is out of range | tried | said the value was beyond the computer's range, after 7 turns |
| 5 other questions | 0 of 5 | answered as before |

The answers were read from the one-line summaries; the train question's was cut off before
its number and was not checked.

**Not fixed:** the 16-bit range. The kernel has double-width arithmetic; words to use and
print it have not been written.

## The rules checked in every state they can reach

`fiw/bantam_check.py`, `tests/test_bantam_check.py`.

The proof gate of `results-gate.md` proves one straight-line word by trying every
input. Bantam's rules branch, call each other and keep a dozen counts, so that kind of
proof does not fit them. What fits is this: run the compiled Forth from **every state the
rules can reach**, with every action the model could send and every outcome an action
could have, and compare each letter the machine prints with the same rules written
again in Python from their description.

| Turn limit | States | Steps checked | Disagreements | Time |
|---|---|---|---|---|
| 1 (plus 2 closing turns) | 264 | 7,638 | 0 | 13 s |
| 2 | 3,676 | 95,474 | 0 | 169 s |
| 3 | 22,954 | 548,692 | 0 | 992 s |

Also checked at each bound:

- **One to one.** Every state of the machine matches exactly one state of the plain
  rules and the other way round. So the Forth keeps no hidden state that the rules as
  described do not have.
- **Nothing forbidden is allowed.** No edit to a kept file, no edit to an unread file
  that is there, and nothing but `done` or `respond` in a closing turn.
- **Never trapped.** From every state, saying `done` again and again ends the task
  within 3 tries.
- **The check can fail.** A rule stated wrongly on purpose is caught.

**What this is and is not.** It is exhaustive inside its bounds: tasks of up to the
limit, two files, two different actions (enough to tell "the same again" from
"another"), two failures. It is not a proof for every turn limit, and not over every
16-bit value a counter could hold. Two things are taken on reading the code, not
checked: that seven scratch variables are written before they are next read, and that
two of each thing stand for any number of them. It runs on the reference machine; that
the model in the weights does the same is the token-by-token check of the tests above.
The state count grew 14 times from limit 1 to 2 and 6 times from 2 to 3, so limit 4
would be hours with this checker as written. It was not run.

At limit 3 every verdict the rules can give was reached, the steer among them (384 times)
and the circles refusal (960).
