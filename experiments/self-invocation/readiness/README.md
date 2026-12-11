# Fixing a premature Forth call

Qwen had already fixed `normalize` in a two-function angles task. Its saved edit still implemented `opposite(degrees)` as `degrees + 180`, which returns 450 instead of 90 for an input of 270. The next reply started with `Action` and tested this partial repair. On the matched request to fix only `normalize`, testing the very same file was the desired action. [Prior first-token experiment](../first-token/README.md) · [Comparison design](design.md).

The single-example correction fixed angles, preserved all 20 originally due commands, and picked up one further repair on a blind Boolean-switch task. A second fit using 72 paired training examples lost that extra repair and also missed a verification on a weekday task. The single-example correction is the better checkpoint in this comparison. Both are opt-in first-token checkpoints. [Single-example capture](evidence.json) · [Three-way comparison and grades](transfer-evidence.json).

## Why a threshold would lose a useful test

We measured how far the first-token score for `Action` exceeded that of its nearest alternative. On the unfinished angles history, `Action` beat the start of a Python block by 4.64 logits. On the earlier tile run, the test that helped Qwen escape an unchanged write won by only 1.90 logits. A constant penalty strong enough to recover angles would suppress that tile test. On the angles request for only one function, `Action` won by 12.75 logits. The wording of the request already affected the choice.

We fitted the smallest Euclidean change to the single `Action` output row that put the Python opening ahead by about three logits on the known error, subject to zero change in the row’s score at the other 57 recorded hidden states. Those constraints cover the other 27 saved decisions, 14 turns from the previous live repairs, and 16 prompted or ordinary replies. They apply before rounding the row to the checkpoint’s FP16 precision. The installer verifies the resulting numbers and compares every byte outside the edited row. [Calibration](calibrate.py) · [Row correction](repair.py).

| Start of the next reply | Original `Action` lead | Corrected `Action` lead |
|---|---:|---:|
| Angles, two functions requested and one fixed | +4.64 | −3.00 |
| Angles, one function requested and fixed | +12.75 | +12.75 |
| Angles, two functions requested and both fixed | +23.68 | +23.68 |
| Tiles, useful diagnostic test after an unchanged write | +1.90 | +1.91 |

These are raw greedy log-probability differences from the installed checkpoints. A negative value means another first token won. Of the 2,816 FP16 coefficients in the row, 2,558 changed.

The existing first-token wrapper runs the corrected row at the start of each reply. The same retry parent still supplies the continuation. Sampling is greedy throughout. The fit involves one known error, so its retest measures regression recovery. Six new modules, frozen before calibration and kept out of the fit, measure transfer separately. [New cases](panels.py) · [Independent function references](references.py).

For each new module we requested one function and supplied its repair, requested two functions and supplied the same partial repair, then requested two and supplied both repairs. We repeated that comparison beginning with the other function. Reversing which function was fixed first also reversed their order in the request. The matched requests use the existing coding template and one dirty workspace receipt.

## What the single-example correction fixed

On the saved angles prefix Qwen supplied both definitions, including `(degrees + 180) % 360`. The grader accepted both functions on all 1,443 inputs apiece. Across the original fixed panel, correct edits rose from 7/8 to 8/8 and exact due calls held at 20/20. All 16 prompted and ordinary controls preserved their first token.

On the six new modules the correction left all 36 first tokens unchanged. Both versions supplied 7/12 correct edits, tested early on the other five unfinished turns, and issued 21/24 exact due commands. Across the 12 three-way comparisons, only four got all three branches right. On this first transfer panel the patch recovered no additional repairs.

## Teaching the distinction on paired edits

We then used the 12 original training modules to make 72 examples. For each module, the first saved file can be correct for a one-function request and incomplete for a two-function request. A third history fixes both functions. Each function takes a turn as the first repair. We adjusted the same `Action` row using the hidden states from these examples. The update targets a lead of eight logits for the desired choice on training examples with a smaller margin. It is orthogonal to the 58 protected hidden states, which retains their old `Action` scores before FP16 rounding. [Fit and held-out module definitions](paired.py).

The six modules above had already exposed the limitation and now serve as diagnostics. Four additional modules covering integer triples, postage units, path components, and Boolean switches serve as a separate blind comparison. All models receive identical prompts, and the parent continues to write code and execute Forth for every arm. [Transfer evaluation](transfer.py) · [Independent grades](transfer_report.py).

| Measured outcome | Earlier first-token model | Single-example correction | Paired training |
|---|---:|---:|---:|
| Original panel, correct edits when work remained | 7/8 | 8/8 | 8/8 |
| Original panel, exact Forth command when due | 20/20 | 20/20 | 20/20 |
| Six diagnostic modules, correct edits when work remained | 7/12 | 7/12 | 7/12 |
| Six diagnostic modules, exact Forth command when due | 21/24 | 21/24 | 20/24 |
| Four blind modules, correct edits when work remained | 3/8 | 4/8 | 3/8 |
| Four blind modules, premature Forth calls | 4/8 | 3/8 | 4/8 |
| Four blind modules, exact Forth command when due | 16/16 | 16/16 | 16/16 |
| Four blind modules, all three matched branches correct | 3/8 | 4/8 | 3/8 |

On `switches`, the single-example correction let Qwen finish `any_on` after it had fixed `all_on`. The paired fit went back to testing the partially fixed file. On `weekday`, the paired fit edited an unrequested second function when the sole requested function was already correct. Those two histories account for every change from the single-example correction on the 60 diagnostic and blind histories. There was also a shared coding error on `postage`. All three models chose to edit, then wrote the same broken whole-unit calculation. Choosing the right operation and carrying out the right repair are separately graded.

The broader update moved the desired first token choice from 66/72 to 72/72 on the training hidden states before quantization. On actual inference it preserved all 58 protected choices of the single-example model. Its two live reruns again matched all 14 prior generated replies and verified both final files. These results show why the blind comparison matters. The extra fit improved its training scores and lost two useful behaviors on the unseen or diagnostic histories. [Portable paired update](paired.npz) · [All captured replies and file grades](transfer-evidence.json).

The follow-up asks Qwen to name the outstanding requested function on these same histories, reverses which function has been repaired, and tests the effect of feeding Qwen its own answer. [Outstanding-function experiment](../outstanding/README.md).

## Live regression checks

In clean workspaces the corrected row reproduced all eight generated replies on tile coordinates and all six on Boolean streaks, token for token. In both sessions the harness restored the original broken file after the first passing public check. Qwen retested immediately, made a new repair, verified that revision, and closed. The final files passed 3,264 tile comparisons and 1,022 streak comparisons. These two tasks contributed protected histories during fitting, so the live runs establish that their behavior survived the correction.

## Reproduce

Use the [existing first-token runtime and GGUFs](../first-token/README.md). Run from the repository root.

```sh
./experiments/self-invocation/run.sh readiness-calibrate
./experiments/self-invocation/run.sh readiness-repair --install
./experiments/self-invocation/run.sh readiness-calibrate --verify-repair
./experiments/self-invocation/run.sh readiness-evaluate
for task in tiles streaks; do
    ./experiments/self-invocation/readiness/live.sh "$task"
done
python experiments/self-invocation/readiness/report.py
```

The installer uses the [portable row correction](readout.npz) and writes a separate GGUF under `out/self-invocation/readiness/`. To refit from hidden states, run `./experiments/self-invocation/run.sh readiness-repair` after calibration. The [capture](evidence.json) contains the known score margins, checkpoint audit, paired token outputs, offline grades, and the live transcripts. On identical histories with identical first tokens the two arms send exactly the same continuation request to the parent. The evaluation decodes each distinct request once and uses the archived continuations for unchanged regression prefixes.

To reproduce the broader fit comparison, continue with the commands below. `readiness-paired --install` applies the portable update to the surgical checkpoint. Omitting `--install` regenerates the row from the 12 training modules. The final comparison reuses a captured continuation only when both the complete token prefix and the sampled first token match.

```sh
./experiments/self-invocation/run.sh readiness-paired --install
./experiments/self-invocation/run.sh readiness-transfer baseline
./experiments/self-invocation/run.sh readiness-transfer evaluate
for task in tiles streaks; do
    ./experiments/self-invocation/readiness/live.sh "$task" paired
done
python experiments/self-invocation/readiness/transfer_report.py
```
