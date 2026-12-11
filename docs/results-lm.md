# Results: the organ beside a real language model, step one

2026-11-16. Design and criteria: `design-lm.md`. Code: `fiw/lm.py`. One start.

## In one paragraph

A frozen Qwen3-0.6B in float16 reads a question in English. A small learned head on
its hidden states chooses two numbers and one of the organ's eight results, and the
adapter and organ compute the answer in float32. Trained on answers only, it is
right on 99.93% of fresh questions in the phrasings it trained on. On phrasings it
never saw it is right on 83.3%, and it answers "is equal" questions by working out
the yes or no itself. By the criteria written beforehand that is a partial pass.

## Numbers

| | Trained phrasings | Held-out phrasings | Wanted |
|---|---|---|---|
| Right, 10,000 fresh questions | 99.93% | 83.3% | 99% and 90% |
| Of the right ones, by the spelled-out route | 88.5% | 82.8% | 95% |

- Language model: 596,049,920 parameters, frozen, float16.
- Learned head: 3,282,184 parameters.
- Reading 50,000 questions through the language model: 43 s. Training the head on
  the kept hidden states: 4.5 s, 2,000 steps.

## Mixed precision

The adapter and organ ran in float32 beside the float16 model. With the spelled-out
route forced, all 6,000 test questions came out exact (`tests/test_lm.py`). The
fixed number reader was exact on 3,000 questions.

## Held-out phrasings: it knows words, not meanings

| Right | Held-out phrasing | What it picked |
|---|---|---|
| 100% | What do you get if you multiply # and #? | mul |
| 98% | If you add # to #, what do you get? | add |
| 98% | Which bits are set in both # and #? | and |
| 95% | Combine # and # with a bitwise XOR. | xor |
| 94–99% | is # bigger / smaller than #? | lt, ult |
| 65% | Signed / Unsigned: does # exceed #? | right operation, numbers the wrong way round |
| 63% | Which bits are set in # or in # or in both? | or, and |
| 54% | Do # and # match exactly? | ult |
| 2% | Which bits differ between # and #? | and |

A new sentence around a familiar word works. A paraphrase with no familiar word
does not. It trained on five or six phrasings an operation, with the language model
frozen.

## Equality: it does the work itself

On trained phrasings, "is equal" questions are 99.6% right but only 28% by the
spelled-out route. When the answer is no it picks `ult` of a number with itself,
which is always 0. When the answer is yes it picks `eq` of a number with itself.
The hidden states already tell it whether the two numbers are the same. This is
what the earlier sighted model did.

## What this does and does not show

**Shows:** a frozen pretrained model's hidden states are enough to drive the organ
from English it has seen phrased, with exact arithmetic in float32 beside a float16
model, from answers alone, in seconds.

**Does not show:**

- **Understanding of new wording.** See the table.
- **The model saying the answer.** The result is a value, not yet tokens.
- **The model's own layers learning.** They are frozen.
- **A comparison with the language model alone.** Skipped, as the design says.

## Step two of the same day: more phrasings, and the model's own layers learning

Two changes, tried one at a time (`--wide`, `--rank 8`). The held-out phrasings are
the same as above. The added training phrasings avoid the held-out ones' own words
(differ, exceed, match, identical, mask, total, combine, "set in", bigger, smaller).
One start each.

| | Trained phrasings | Held-out phrasings | Right ones by the spelled-out route | Training |
|---|---|---|---|---|
| Frozen, 5–6 phrasings an operation | 99.93% | 83.3% | 88.5% / 82.8% | 4.5 s |
| Frozen, 12–15 phrasings | 99.87% | 89.5% | 87.5% / 86.3% | 15 s |
| Layers learning, 12–15 phrasings | 99.90% | 92.8% | 67.7% / 65.4% | 355 s |

- **Layers learning:** low-rank corrections (rank 8) on two attention matrices in
  each of the 28 layers, 1.1 million parameters, with the 3.3 million of the head.
  The model ran in bfloat16 over float32 weights, the organ in float32.
- **Held-out phrasings now pass** the 90% wanted. XOR paraphrases went from 50% to
  88%. Weakest: add 82%, XOR 88%, AND 89%.
- **It cheats more.** With its layers free to learn, the model also takes its own
  route on signed and unsigned comparisons: about 40% by the spelled-out route,
  from 99% when frozen. Equality 19%. The answers are still right (99.5% or more),
  so it is working out yes or no itself. Which routes it takes was not broken down.
- **Memory.** Backward through the model costs about 85 MB a question, so 128 a
  step. Forward only, 512 a step fits easily.

So more wording and learning layers buy understanding of new wording, and learning
layers also buy more cheating. The obvious next test is to hide the digits from the
pass that chooses the route, so that only wording can decide it.

## Step three of the same day: the digits hidden from the route-choosing pass

`--blind`: the language model sees one `#` for each number, so its hidden states
are the same whatever the numbers are (`tests/test_lm.py`). The numbers are still
read off the real digit tokens by the fixed code and computed by the organ. One
start each, same held-out phrasings.

| 12–15 phrasings an operation | Trained phrasings | Held-out phrasings | Right ones by the spelled-out route | Training |
|---|---|---|---|---|
| Frozen, sees digits | 99.87% | 89.5% | 87.5% / 86.3% | 15 s |
| Layers learning, sees digits | 99.90% | 92.8% | 67.7% / 65.4% | 355 s |
| Frozen, blind | 100% | 80.3% | 100% / 96.7% | 18 s |
| Layers learning, blind | 100% | 99.19% | 100% / 100% | 234 s |

- **All three criteria are met** by the last row: 99% trained, 90% held-out, 95% by
  the spelled-out route.
- **The cheating is gone**, as it has to be: nothing that chooses the route can see
  a number. Every right answer was computed by the organ.
- **Held-out, layers learning:** seven operations at 100%, add at 93.5%.
- **Frozen and blind is worse on new wording** (80.3%, OR and XOR paraphrases about
  45%) than frozen and sighted. Part of the sighted score was the model answering
  by itself.
- **How much this is.** A blind model is right or wrong on a whole wording at once,
  so 10,000 held-out questions are really 18 held-out phrasings in a few hundred
  layouts with the sentences beside them. It is a small test of new wording.
- **Slower to find.** Both blind runs sat near 55–65% until the weighting sharpened
  after the half-way point, then went to 100%.

## Later the same day: three starts, said answers, two operations

**Three starts of the best configuration** (layers learning, digits hidden):

| Start | Trained phrasings | Held-out phrasings | By the spelled-out route |
|---|---|---|---|
| 1 | 100% | 99.19% (add 93.5%) | 100% |
| 2 | 100% | 100% | 100% |
| 3 | 100% | 100% | 100% |

**Said answers** (`fiw/say.py`, start 2): 5,000 questions in trained phrasings and
5,000 in held-out phrasings, every one said exactly right. Here the digits are
written at the output by fixed code; see `results-use.md` for the learned version.

**Two operations in English** (`fiw/lm2.py`), such as "Multiply 37 by 144, then add
9 to the result." Blind, six choices, organ then adapter then organ, 8 sets of
numbers a wording. One start, 1,200 steps, 298 s, 3,514,386 learned parameters.

| 3,000 wordings, 8 sets of numbers each | Right | By the spelled-out route | Uses the first result |
|---|---|---|---|
| Trained pairs of operations and sentence frames | 100% | 99.8% | 100% |
| 8 pairs of operations never trained on | 100% | 100% | 100% |
| A sentence frame never trained on | 100% | 99.2% | 100% |

The wordings are built from three phrasings for each first operation, two or three
for each second, and four frames. It is a small grammar, written by me.
