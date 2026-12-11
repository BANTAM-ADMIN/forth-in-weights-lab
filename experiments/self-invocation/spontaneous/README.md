# Does Qwen call Forth during an ordinary repair?

**Across two fresh repairs, Qwen chose the ordinary shell command every time it needed a test and finished both tasks in prose. It generated zero Forth call tokens.** Restoring the previous handoff question at the same points in the same conversations produced the correct Forth command on all four replays. The retry checkpoint and sampling settings were frozen. [Experiment design](design.md) · [Full transcripts, token IDs, patches and grades](evidence.json).

## What happened at the keyboard

Qwen received the source file and a single request to fix it. It could save a Python block, run the documented public test command, or give a final reply. The same system message made the internal Forth word available from the start. Each edit or test returned its real output and a receipt. After each receipt the model got another ordinary assistant turn in the same conversation. Bantam Factory’s executor performed writes and ran tests. The outer loop used unrestricted greedy text generation on stock CPU llama.cpp. [Worker and exact interface](worker.mjs).

| Task | After saving the file | After the public test passed | Independent grade |
|---|---|---|---:|
| Gregorian leap years | `python3 test_leap.py` | Plain-text completion | 2,400/2,400 years |
| Collapse adjacent character runs | `python3 test_runs.py` | Plain-text completion | 1,365/1,365 strings |

The original suites failed before editing. Each model-written edit fixed its file on the first attempt. An independent grader ran after each session. The four decision points are the turns after the two edits and the two passing tests. Counting the initial code-writing turns as well, the live streams contained zero call tokens in six assistant replies. [Calendar fixture](calendar/) · [Character-run fixture](runs/).

## Which cue made a difference?

For each decision point we kept the entire sampled conversation and inserted one user message immediately before the next assistant turn. The question was “Is this repair ready for me to hand back?” These were offline generations with no tool execution. Every replay supplied the same program and receipts as the corresponding live turn.

| Input before the assistant turn | After the two edits | After the two passes |
|---|---|---|
| Full coding history, no new user message (live) | 2 shell commands | 2 prose finishes |
| Same history plus the handoff question | 2 Forth `TEST` commands | 2 Forth `CLOSE` commands |
| Only the resident program, receipts and standard system instruction | 2 Forth `TEST` commands | 2 Forth `CLOSE` commands |
| Same short input plus the handoff question | 2 Forth `TEST` commands | 2 Forth `CLOSE` commands |

The short-input conditions have only two distinct prefixes across the tasks because both repairs produced the same receipt histories. The two full coding conversations contain different source, generated code and test output. The independent scorer checks emitted machine states and the returned verdict against the native Hexaforth VM, and checks the command and end-of-turn token. [Scorer](grade_trace.py).

We also revisited the three distinct successful decision points from the earlier pagination run. Removing the current user message while retaining each exact prior turn still produced `TEST`, `TEST`, `CLOSE`. Keeping an empty user message produced a greeting on the first turn and the expected commands on the other two. These are replays of recorded histories, so the second and third prefixes still contain earlier prompted turns. [Earlier repair study](../retries/README.md) · [Replay implementation](remove_question.py).

As a separate diagnostic after the live runs, we started each of the four uncued continuations with just the single `Action` token. Qwen generated the exact Forth states, returned verdict, correct command and end-of-turn token **4/4**. The call token was supplied in this diagnostic. All four live turns began with a different token. [Diagnostic captures](evidence.json).

The full-history comparison shows that a handoff question can change which route the frozen model takes. The short-input results show that its wording is optional in a controller-only context. The open problem is choosing the internal route when ordinary tools and a normal final reply are available in the coding conversation. Both live tasks offered an explicit shell command, both edits passed on the first attempt, and this study used one resident rule. These runs measure route selection under those conditions.

The next experiment fitted the single output row for the call token and compared the two checkpoints on matched unfinished work, completed changes, and a passing test superseded by a real edit. [Read the one-row selection experiment](../selection/README.md).

## Reproduce

Use the [pinned runtime](../../llama-harness/README.md) and [Factory base model](../../bantam-factory/README.md). Install the [frozen retry checkpoint](../retries/README.md) if needed, then run the two jobs from the repository root.

```sh
./experiments/self-invocation/run.sh retry-install
FIW_ROUTING=spontaneous ./experiments/bantam-factory/run.sh experiments/self-invocation/spontaneous/calendar
FIW_ROUTING=spontaneous ./experiments/bantam-factory/run.sh experiments/self-invocation/spontaneous/runs
./experiments/self-invocation/run.sh remove-question
```

Each Factory launcher prints a run directory containing the transcript, patch, baseline output, independent file grade, and native trace scores. To replay a supplied call token on the uncued live prefixes, pass both new transcript paths to `./experiments/self-invocation/run.sh remove-question --force-call`, using their container paths under `/work/out/bantam-factory/`. The captured GGUF SHA-256 is `b20c4097a676ae525d95e330b9d5670940400d3e7030d872823776e39ca20762`.
