# The gate: words admitted on proof

2026-11-15. Follows `results-kernel.md`. Numbers are from `./run.sh pytest -s tests/test_prove.py`
(6 tests, passing; 52 in the whole suite).

## What was shown

A word typed at the real kernel, compiled by it inside the machine, is taken back out
of the machine's memory and admitted to a ledger only on a proof that it does what it
is meant to. The proof is by exhaustion: at 16 bits a word that reads one cell has
65,536 states and one that reads two has 4,294,967,296, and all of them are run.

| Word typed | What the kernel compiled | Meant | Result |
|---|---|---|---|
| `: dec 1- ;` | `8000 6480 643c 7403` | T - 1 | proven, 65,536 states |
| `: neg1 -1 ;` | `8000 6480 7403` | push -1 | proven, 1 state |
| `: sign s>d ;` | `8000 64a0 7403` | T, then its sign | proven, 65,536 states |
| `: sq dup * ;` | `6404 647c 7403` | T × T | proven, 65,536 states |
| `: cube dup sq * ;` | `6404 6404 647c 647c 7403` | T × T × T | proven, 65,536 states |
| `: avg 2dup + 2/ ;` | `6434 00fa 7403` | | unproved: it calls another word |
| `: mx 2dup < if swap then drop ;` | `64a4 3018 6020 600c 7403` | | unproved: it branches |

The ledger is written to `out/dictionary.json`.

## The superoptimizer's shorter forms, proved

`hexaforth-superopt` found shorter forms at 64 bits and tested each on a million states,
calling that "testing, not proof". At 16 bits they are now proved:

| Word | Shorter form | Result |
|---|---|---|
| `-1` in one instruction (`N == N`, pushed) | `6094` | the same as `0 invert` on all 4,294,967,296 states |
| `1-` in two | `6094 643c` | the same as T - 1 on all 4,294,967,296 states |
| `s>d` in two | `6064 64a0` | the same as the sign of T on all 4,294,967,296 states |
| its false `s>d` candidate #7 | `64a4 64a0` | refuted: N = 0x8000, T = 0xFFFF gives -1 where 0 is meant |

And the kernel as built still compiles the long forms: `1-` is three instructions and
`-1` is two, where two and one are proved to do.

## Limits

- **Straight-line, pure words only.** No branch, call, fetch, store or port. Most real
  words are not that. `avg` and `mx` above are refused, not passed.
- **At most two cells read.** Three is 2^48 states.
- **16 bits only.** Nothing here says a form holds at 32 or 64.
- **The prover's own model of the instructions** is a third implementation. It agrees
  with the reference model on 6,828 cases over 1,188 of the 1,356 pure instructions;
  the rest read their own return address and are refused.
- **The proof is of the instructions, not of the transformer.** That the circuit runs
  those instructions exactly is the earlier result.
