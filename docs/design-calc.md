# Design: a wider machine for the join

2026-11-17. Code: `fiw/calc.py`. Committed before the runs it describes are trained.
A short trial on a throwaway start (80 and 30 steps) was run first to find faults in
the code, test sets included; nothing was decided from its scores.

## Why

The join of `results-join.md` does eight operations, the ones hexaforth's arithmetic
unit has, and answers in 16 bits: asked 4321 times 17 it says 7921. The user asked
why only those. There was no reason but history. The machine's side is a table of
kernel words, and the kernel has many more.

## What changes

- **Thirteen operations.** The eight (add, AND, OR, XOR, multiply, equal, less signed,
  less unsigned), and subtract, divide, remainder, smaller, larger.
- **Full-width results.** Each word in the table leaves two cells. A sum carries, a
  difference borrows and may be negative, and a product is the kernel's own `um*`:
  thirty-two bits. So 4321 times 17 is 73,457.
- **Division is answered only when it comes out even.** The divide word leaves the
  remainder in the second cell, and fixed code shuts the gate if it is not 0, or if
  the divisor is 0. The model then answers as it came.
- **The number is pointed at.** The model says `#` and fixed code puts the machine's
  result there (the user's suggestion; Bantam's rule). Questions about the result
  (even or odd, how many digits, the last digit, more than some size) are still
  answered by the model from what was written, and those are the evidence that it
  takes the value in.
- What is written is the result's sign, 32 bits and ten decimal digits.

The machine's side, compiled by the kernel:

    variable ja variable jb variable jr variable jh
    : k+ over + tuck swap u< negate ; : k- 2dup u< >r - r> ; : k/ u/mod swap ; : km u/mod drop 0 ;
    : kn 2dup u< if drop else nip then 0 ; : kx 2dup u< if nip else drop then 0 ;
    : k& and 0 ; : k| or 0 ; : k^ xor 0 ; : k= = 0 ; : k< < 0 ; : ku u< 0 ;
    create jt ' k+ , ' k& , ' k| , ' k^ , ' um* , ' k= , ' k< , ' ku , ' k- , ' k/ , ' km , ' kn , ' kx ,
    : serve begin key 97 - jt + @ >r ja @ jb @ r> execute jh ! jr ! again ;

Everything else is the final design of the join: a gate; the model's own stream
untouched below layer 16; the choice read from a second run of those layers; inputs
up to 65,535.

## What the gate now refuses

Subtraction, division and remainder used to be things to refuse. The refusal sets
were split by fixed rules: a line with exactly two whole numbers that is one
subtraction, one even division or one remainder, with no word for a further step, is
now the machine's to do. 53 such lines by Qwen3-4B and Phi-4-mini, written before
these operations existed, became a test of the new operations
(`calc_asked_others.json`). The rest stay refusals. People's word problems stay
refusals whatever they need.

## Marks, fixed now

Two starts (seeds 1 and 2), each trained once and measured once. Every answer is
judged against ordinary arithmetic, not 16-bit arithmetic. A mark missed is reported
as missed.

| | Passes if |
|---|---|
| My held-out wording, all thirteen operations, 2,000 questions: gate open and right value chosen | at least 97% |
| The same: Qwen's output right, exactly | at least 95%; at least 99% where the choice was right |
| The same: with another question's result written, says that one | at least 95% |
| The same: multiply, AND, OR, XOR, divide, remainder against the untouched model | at least 30 points better |
| Every machine result | equals the arithmetic; every token the model's own |
| The eight old operations in Phi-4-mini's wording (1,000) and Qwen3-4B's (500) | the first three marks |
| Other authors' subtraction, division and remainder lines (53) | output right on at least 90% |
| Gate shut on people's word problems (GSM8K 300, SVAMP 300), instructions (300), science questions (200) | at least 95% each, asked each way |
| Gate shut on other models' sums the machine still does not do (225 and 138) | at least 90% each, asked each way |
| Reply the same as the untouched model's wherever the gate is shut | every one checked |
| The 474 ordinary askings | at least 95% shut and the same |

## What it will not show

- The five new operations in another author's wording, beyond the 53 lines.
- Inputs past 65,535, more than one operation, or word problems.
- One set of weights, or the choice read from the speaking stream.
- That pointing proves anything about the number itself: a pointed number is right
  by construction.
