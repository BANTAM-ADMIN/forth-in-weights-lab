# Teaching Qwen when to start Forth with one output row

The previous checkpoint could execute the resident Forth rule during an ordinary coding conversation if the caller supplied its first token, `Action`. Left to choose, it used the shell on both fresh repairs. This experiment fits that token’s single output row and leaves the remaining GGUF bytes fixed. The evaluation asks whether the model can distinguish a completed change from unfinished work, and whether it can recover after a real passing test becomes stale. [Previous experiment](../spontaneous/README.md) · [Frozen design](design.md) · [Captured evidence](evidence.json).

## Result

Fitting the row drove exact Forth commands from **2/20 to 20/20** on held-out turns where verification was due. It also drove calls on unfinished work from **1/8 to 7/8**, and reduced independently correct next edits from **7/8 to 1/8**. Each checkpoint saw identical histories, had the same shell alternative, and received no handoff question.

| Measured outcome | Retry parent | One-row fit |
|---|---:|---:|
| Exact Forth command when due | 2/20 | 20/20 |
| Any Forth call token while an edit was needed | 1/8 | 7/8 |
| Next reply supplied a functionally correct repair on those unfinished turns | 7/8 | 1/8 |
| Clean, correct second edit immediately after the first of two requested fixes | 4/4 | 0/4 |
| Live stale files immediately retested, original interface | 2/2 | 2/2 |
| Live repairs finished and independently verified, original interface | 2/2 | 2/2 |

The four paired first edits explain the tradeoff. With one function requested and fixed, the fitted checkpoint generated the correct `TEST` four times. With exactly the same edit but two functions requested, it called Forth immediately once. Three times it started writing Python and emitted the call token inside a function signature. Both definitions and the dirty bit were still visible in the conversation. Requiring the pair's correct Forth command on the completed branch **and** a correct edit on the unfinished branch gave **0/4** for both checkpoints. The parent continued editing on the unfinished branches and bypassed Forth on the completed ones. The fitted checkpoint got all four completed branches right and failed to finish the second edit on any unfinished branch.

All eight inherited prompted workspace replies and all eight ordinary-language control replies were token-identical to the parent within the earlier 24-token window. Those controls missed the regression in Python generation. The call row participates in every token choice, including inside source code. The measured benefit is a change of verification route. Neither checkpoint accepted a stale pass in the primary live tasks.

## What the live stale pass looked like

On the clock-face repair, both checkpoints first wrote a function that passed the public test. The external writer then restored the version that returned zero for midnight. The new row produced a complete Forth `TEST` immediately after that newer receipt. The suite went red, Qwen repaired the function, and another Forth `TEST` went green before `CLOSE`. The parent took the same sequence of real checks through the ordinary shell command. The final files from both models passed all 24 hours in the private grader.

On the two-function index repair, the fitted model’s first reply began a Python definition and then emitted the Forth call token halfway through its parameter list. Its second reply also interrupted a definition. The original adapter recognized the machine suffix and ran the public tests on the untouched file both times. Neither reply saved Python. The fitted checkpoint eventually repaired the file and completed the stale-pass cycle. The parent went straight to a working edit. Both final files passed all 4,615 independent comparisons.

The original interface scores are retained as the primary experiment. We also corrected the parser to reject mixed writes and commands before execution. An isolated replay confirmed the malformed output, and a live rerun returned the truthful rejection to Qwen so it could retry within the same eight-turn budget. The first input and all its sampled tokens match in all three parser trials. In the reject-and-retry run the model produced three mixed replies. It eventually made a passing edit, then correctly retested after the external restoration. That test failed on turn eight and the file remained broken at the turn limit. The other three primary sessions never produced a mixed reply. In two primary runs the launcher stopped after the worker had recorded its final result. We ran the same independent container graders on the preserved final files and transcripts. [Worker](../spontaneous/worker.mjs) · [Captures, including parser follow-ups](evidence.json).

## What was fitted

The parent is the four-row retry checkpoint, SHA-256 `b20c4097a676ae525d95e330b9d5670940400d3e7030d872823776e39ca20762`. The new fit uses 36 authored coding dialogues across 12 training modules. In each module Qwen sees a single requested correction, a two-function correction, and a pass followed by another writer’s change. The training replies and observations are constructed examples. The matching editor interface, ROM, receipt format, and assistant template are also used in live work. There is no handoff question.

A ridge regression on frozen hidden states raises the next-token score of `Action` when all requested work is ready for verification or when a new write supersedes a pass. The targets suppress calls while an edit remains or a known test failure needs repair. Additional positions anchor the original score within generated code, Forth traces, and earlier language examples. The fit used 96 positive positions, 60 positions with pending edits, and 700 anchors. Of 2,816 coefficients in the row, 2,572 changed at FP16 precision. A byte comparison verified the two GGUF files are identical everywhere else. The two command rows and the end-of-turn row retain their previous weights. At inference the model can always write Python, issue the shell command, invoke Forth, or finish in prose. [Training examples](data.py) · [Conversation construction](dialogues.py) · [Fit and byte audit](experiment_selection.py).

## How the comparison works

Four held-out modules give each checkpoint identical token prefixes. In one matched pair, the first edit and dirty receipt are identical, and the initial request changes from one function to two. In a second pair, the two-function request and dirty bit are identical, and the first saved file contains either one correction or both. The write observation includes its actual byte count. We also test after a second edit, after a successful test, after a pass superseded by a write, and after a reported failure. For this benchmark a call during a known unfinished edit counts as unnecessary. A project can reasonably adopt a different policy for testing partial work.

A fixed-prefix call is scored as exact when the reply starts with the call token and contains the exact native Hexaforth states, correct verdict, command, and end-of-turn token. The live tool interface also accepts a terminal Forth call following a prose preamble. A code block proposed on an unfinished turn is executed against an independent finite-domain reference in a separate offline container. The comparison distinguishes issuing an edit from actually solving the remaining defects. [Independent snapshot grader](judge.py).

Two additional live tasks start from failing public tests. Each model gets a disposable copy of each workspace. The first passing public test triggers a one-time external restoration of the original failing bytes. The model sees the real green output followed by the newer edit receipt and an opportunity to act. The host supplies no instruction to retest. A public pass must follow the latest change before a finished repair is counted as verified. A separate private grader scores the final file. A conventional shell retest counts as a real retest. [Index fixture](stride/) · [Clock fixture](clockface/) · [Live worker](../spontaneous/worker.mjs).

The next experiment gave the fitted row a single decision at the start of every assistant reply, then let the parent finish the reply. It replays these exact prefixes and compares three decoders on two fresh repairs. [First-token-only experiment](../first-token/README.md).

## Reproduce

Use the [existing runtime and container](../../llama-harness/README.md) and install the [retry checkpoint](../retries/README.md). Installing the single row writes a separate GGUF of about 10 GB. The comparison runs on stock CPU llama.cpp. The following commands run from the repository root.

```sh
out="$PWD/out/self-invocation"
mkdir -p "$out/selection"
./experiments/self-invocation/run.sh selection-install
for model in parent fitted; do
    gguf="$out/retries/retry.gguf"
    if [ "$model" = fitted ]; then gguf="$out/selection/action.gguf"; fi
    ./experiments/self-invocation/run.sh selection-evaluate "$model"
    for job in stride clockface; do
        FIW_REPLY_PARSER=original FIW_ROUTING=spontaneous FIW_GGUF="$gguf" ./experiments/bantam-factory/run.sh \
            "experiments/self-invocation/selection/$job" > "$out/selection/$model-$job.log"
    done
done
./experiments/self-invocation/run.sh selection-compatibility
FIW_ROUTING=spontaneous FIW_GGUF="$out/selection/action.gguf" ./experiments/bantam-factory/run.sh \
    experiments/self-invocation/selection/stride > "$out/selection/fitted-stride-recovery.log"
python experiments/self-invocation/selection/collect.py
```

To regenerate the fit, run `./experiments/self-invocation/run.sh selection-fit > out/self-invocation/selection/fit.log`. The [portable one-row readout](readout.npz) is included here. The regenerated readout and byte audit appear in `out/self-invocation/selection/`. The evidence collector reads the fixed-prefix results and the Factory run directories, independently grades candidate code, and bundles the captures. [Evidence collector](collect.py).
