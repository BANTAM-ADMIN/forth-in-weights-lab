# The organ beside a real language model, step one

2026-11-16. Follows `results-reflex.md`. Written before anything here was run.

## The question

So far the learned part was a tiny model trained from scratch on symbols. Can the
layers of a real pretrained language model say what the organ should compute, from a
question asked in English?

## The setup

- **The language model:** Qwen3-0.6B, 596 million parameters, frozen, run in
  float16.
- **The question:** English, one operation, two numbers that matter and up to two
  that do not. "Ticket 513 is closed. What is 40112 times 37?"
- **Reading the numbers (fixed, not learned):** Qwen's tokenizer gives one token per
  digit. Fixed code turns each run of digit tokens into a value. The adapter turns
  the value into bits.
- **The learned part:** a small head on the language model's hidden states at four
  depths. From the last token it points at two of the numbers (IN and N) and picks
  one of the organ's eight results. It never computes.
- **The arithmetic:** adapter and organ in float32, beside the float16 model. This is
  the mixed-precision arrangement, measured rather than argued.

## Training

Answers only, as before: every choice of two numbers and a result is tried in whole
numbers, and the loss is minus the log of the chance of a working choice. Flat
weighting for the first half (`results-reflex.md`). The hidden states are computed
once and kept, so training the head takes seconds.

## What would count as an answer

- **Yes:** at least 99% right on fresh questions in the phrasings trained on, and at
  least 90% on phrasings never trained on. At least 95% of right answers by the route
  the question spells out.
- **It memorised phrasings:** right on trained phrasings, poor on held-out ones.
- **It cheats:** right answers by other routes, such as working out a yes/no itself
  and using `eq` to say it. The earlier sighted model did this.

## What this would and would not show

**Would:** that a pretrained model's hidden states carry what is needed to drive the
organ from English, and that the organ runs exactly in float32 beside a float16 model.

**Would not:**

- **The model saying the answer.** The result is a value here. Writing it back into
  the model's stream so that it says the digits is step two.
- **The model's own layers learning.** They are frozen. Training them is step three.
- **The number reader inside the weights.** It is fixed code on token ids for now.
- **A comparison with the language model alone.** Skipped: its answers wrap at
  65,536 here and it has not been told so. Asked once, it gave "148,4184" for
  40112 times 37.
