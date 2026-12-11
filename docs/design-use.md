# The model using a computed result

2026-11-16. Follows `results-lm.md`. Written before anything here was run.

## What is missing

In `fiw/say.py` the answer is written at the output: the code is handed the token and
writes its direction into the last hidden state. The model's layers never work on
the result. This test asks whether they can.

## The question

If the organ's result is written into the middle of the language model, can the
model's own later layers and its own output layer say it, and say things that follow
from it?

## The setup

- **Router (already trained, frozen here):** the blind single-operation model of
  `results-lm.md`. It chooses the route; the adapter and organ give the value.
- **The write:** the value becomes its five decimal digits (fixed circuit) and its 16
  bits (adapter). A learned linear map turns those 66 numbers into one vector, added
  to the hidden state after layer 14 of 28, at the last token of the prompt.
- **Speaker (learned):** Qwen3-0.6B again, with its own low-rank corrections. It sees
  `#` for every number, so the write is its only source of the value. It then
  produces the answer token by token through its ordinary output layer. Nothing is
  forced.

## The questions

The base question, in the phrasings of `fiw/lm.py`, for the five operations with a
numeric result, followed by one of:

| Asked | Said |
|---|---|
| nothing more | the result, in digits |
| Is the result even or odd? | even / odd |
| How many digits does the result have? | 1 to 5 |
| What is the last digit of the result? | 0 to 9 |
| Is the result more than one hundred / one thousand / ten thousand / thirty thousand? | yes / no |

Saying the digits is copying. The other four need the layers after the write to work
something out from it. The last needs them to judge size against a number given in
words.

## Training

Ordinary next-token training on the answer text. The speaker's corrections and the
write map learn. The router, organ, adapter and decimal circuit do not.

## Measures

- **Right:** the whole answer, greedy, on fresh numbers; and on base phrasings never
  trained on.
- **Swap:** write the value from a different question. The answer should follow the
  value written, not the question's own.
- **No write:** the same model with nothing written. One control, to show the value
  comes from the write.

## What would count as an answer

- **Yes:** digits, even/odd, digit count and last digit each at least 99% right; the
  size question at least 95%; under a swap, at least 99% of answers follow the value
  written; with no write, digits right under 1%.
- **It can copy but not use:** digits right, the others poor.

## What this would and would not show

**Would:** that a value computed exactly outside the model's learned layers can be
handed to them mid-way, with no token in between, and that they carry it and work
from it.

**Would not:**

- **Reasoning of any depth.** These are one-step properties of one number.
- **The model deciding when to compute.** Every question here needs the organ.
- **Ordinary conversation surviving.** Not measured.
- **The speaker seeing the question's numbers.** It is blind, to keep the write its
  only source. A model that sees the digits and also receives the result is a later
  test.
