# Results: the language model using a computed result

2026-11-16. Design and criteria: `design-use.md`. Code: `fiw/use.py`. One start.

## In one paragraph

The organ's result was written into the middle of Qwen3-0.6B, after layer 14 of 28,
at one position. The model saw `#` for every number, so the write was its only
source of the value. Its later layers and its ordinary output layer then said the
result, and four things that follow from it, with nothing forced at the output.
All five were 100% right on 2,000 fresh questions, in trained and in never-seen
phrasings. When the value from a different question was written instead, the answers
followed the value written.

## Numbers

2,000 questions each. Trained in 355 s, 1,500 steps, 1,215,488 learned parameters
(the write map and low-rank corrections). The router chose the right value on 100%
of both sets.

| Asked | Right, trained phrasings | Right, held-out phrasings | Follows a swapped value (trained / held-out) | Right with nothing written |
|---|---|---|---|---|
| The result, in digits | 100% | 100% | 99.8% / 98.8% | 0% |
| Even or odd? | 100% | 100% | 100% / 100% | 58% |
| How many digits? | 100% | 100% | 100% / 100% | 10% |
| The last digit? | 100% | 100% | 100% / 100% | 15% |
| More than one hundred / thousand / ten thousand / thirty thousand? | 100% | 100% | 100% / 100% | 57% |

Against the criteria: met, except that digits under a swap on held-out phrasings
were 98.8% where 99% was wanted.

## What happened on the way

The first run gave the router the question with the extra sentence attached. It had
never seen that, and chose the wrong value about 10% of the time. The speaker
followed whatever was written (swap 100% on the four derived questions), so the
end-to-end score was the router's. The router now reads the base question alone.

## What this does and does not show

**Shows:** a value computed exactly outside the learned layers can be handed to
them mid-way, with no token in between. They carry all five digits to the output
and work simple things out from it, including judging its size against a number
given in words. The swap shows the write is the cause.

**Does not show:**

- **Reasoning of any depth.** One-step properties of one number. Four size
  thresholds.
- **The model deciding when to compute.** Every question needs the organ.
- **Ordinary conversation surviving** the corrections. Not measured.
- **A model that also sees the digits.** The speaker is blind.
- **One model.** The router and the speaker are two copies of Qwen with different
  corrections.
- **Repeatability.** One start.
