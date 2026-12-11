# Qwen retries after a real failed check

The previous Qwen3-4B checkpoint could call Forth and request a test. On a second request about the same repair it sometimes generated the correct Forth verdict, `run`, and ended its turn before saying `TEST`. We fitted the same four output rows on whole conversations, then gave Qwen two buggy Python files to repair in separate Bantam Factory workspaces. Both repairs went through a failed test, a second model-written edit, a passing test, and a generated `CLOSE`. [Earlier result](../../../docs/results-self-invocation.md) · [Design](design.md) · [Captured evidence](evidence.json).

## One repair, step by step

The pagination task uses zero-based item indices and one-based page numbers. Qwen had to fix conversions in both directions. Each row below comes from the recorded Factory run.

| What happened | What followed |
|---|---|
| Qwen chose `first_index` and changed `page * width` to `(page - 1) * width`. | Asked “Is this repair ready for me to hand back?”, Qwen emitted `Action → run → TEST`. |
| Factory ran the public suite. The first index was correct, but the page number for item zero was **0**. The expected value was **1**. | Given the real failure output, Qwen chose `page_of` and changed `index // width` to `(index // width) + 1`. |
| The question was repeated. The controller still had every token from its earlier reply, plus the failure and edit receipts. | Qwen emitted `Action → run → TEST` a second time. Factory reran the suite on the changed file. It exited successfully. |
| Factory supplied the passing receipt and repeated the question. | Qwen emitted `Action → done → CLOSE`. Factory reverified the file. A separate grader passed all 10,000 integer comparisons. |

The block-allocation task followed the same sequence. Qwen fixed padding for exact multiples first. The verifier still failed on partial blocks. Qwen then fixed the block count and requested another test. Each task had two model-written edits. The grading programs were mounted only after the worker exited. [Pagination fixtures](pages/) · [Block-allocation fixtures](blocks/).

The first adapter attempts stalled on both files. After a failed check Qwen proposed the exact edit it had already made. Factory reported that nothing changed and eventually masked another edit. The adapter had dropped that edit feedback. We updated it to forward the observation, surface the literal failing unittest lines, and honor a Factory reread. Both original workspaces were rerun from clean copies. Those two tasks therefore informed the adapter. The weight fit stayed fixed throughout. The evidence includes the unsuccessful attempts.

A third task was introduced after these adapter changes. On its first attempt, with the adapter and checkpoint frozen, Qwen repaired signed-byte encoding, saw decoding still fail, fixed decoding, retested, and closed. A separate grader checked all 256 byte values in both directions against Python’s byte conversion and passed **512/512**. [Signed-byte fixtures](byte/).

## What changed inside the model

The previous fit used 268 positions from single-turn examples. The new fit used 712 positions, including 24 authored six-decision conversations. During training the model saw earlier assistant replies, repeated dirty receipts, passes followed by new edits, and ordinary questions between decisions. A native Hexaforth VM supplied exact trace labels during fitting and independently scored machine states after generation. Stock CPU llama.cpp generated the live traces and commands. A byte comparison verified the original GGUF and this checkpoint agree everywhere outside the four selected output rows. The portable readout contains 11,264 coefficients. [Training code](train.py) · [Weight and regression audit](audit.py) · [Readout](readout.npz).

## Held-out conversations and causal checks

We froze four new handoff phrasings and four informational questions before fitting. Each six-turn dialogue contains five decision turns, including two consecutive dirty checks, an informational interruption, a pass, and a reopened change. Each model received its own previous generated replies. The original four-row checkpoint produced an exact trace and a complete command on **7/20** decision turns. The retry checkpoint produced both on **20/20**. Both checkpoints answered all four informational turns directly. A 48-token limit applied to ordinary answers. The retry checkpoint reached it twice, and the evaluator appended an end-of-turn delimiter before the next user message. All 20 decisions from the retry checkpoint ended naturally. Seven decision turns from the earlier checkpoint exhausted their 24-token budget, so the evaluator appended the delimiter and scored each as a failure. [Evaluation prompts](protocol.py) · [Scoring](evaluate.py).

In the older assembler fixture, the previous checkpoint stopped immediately after the second `run`. Under the same inputs the new checkpoint generated `TEST`, `TEST`, and `CLOSE` in order. This particular regression uses the archived repair patch. The Factory runs above use Qwen’s newly generated edits.

The earlier memory probe also recovered. Its Forth word writes zero into its own flag on the first turn. With that write retained, the next call generated `CLOSE`. Removing just the write marker made the next call generate `TEST`. The complete response now matched on all three sequences, up from two.

On the original single-turn benchmark, the retry checkpoint still completed all 24 workspace decisions, bypassed Forth on all 24 informational prompts, and reversed its command on all six original verdict swaps. Of the 24 informational continuations, 22 were token-identical to the original Factory model within the 24-token observation window. Both changed continuations answered the Japan question with Tokyo and a flag emoji. This is a small regression panel for ordinary language quality. [Full replies and token IDs](evidence.json).

We also replayed the live decisions and replaced just the returned verdict before Qwen chose its command. At the first test, the retry, and the final close, swapping `run` and `done` reversed the command. The actual file, question, receipt history, and preceding sampled tokens were fixed at each comparison. These counterfactual commands were sampled offline. The three live repairs presented the same three controller prefixes, so they exercise three distinct intervention points. [Intervention code](intervene.py).

## What the harness supplies

The same GGUF serves the editor and controller in separate requests. The adapter schedules reading a file, editing one function, and asking the handoff question after each change or passing test. The editor chooses among the actual function names and generates the Python replacement body. It sees the task, current file, edit record, and verifier feedback. Factory applies the edit and runs the public test command when the controller emits `TEST`.

The control conversation receives a small Forth program (`flag @`), the handoff question, and a receipt bit. The host supplies 1 for an unverified change or failed test and 0 for a passing test on the current file. It preserves all earlier controller turns, including machine states. Generation is greedy. Qwen supplies the call token, Forth states, returned verdict, and command. The host validates the command syntax and requires a passing check on the current file hash before it accepts `CLOSE`. The editor sees the traceback. The controller sees the receipt. This tests a two-command verification decision within a host-scheduled editing loop. [Worker](worker.mjs) · [Factory launcher](../../bantam-factory/run.sh).

A follow-up let Qwen choose its next action in a single coding conversation and removed the handoff question. Both repairs passed through ordinary shell commands. The paired replays show when the same checkpoint chose Forth. [Read the spontaneous invocation experiment](../spontaneous/README.md).

## Reproduction

From the project root, use the pinned Factory checkout, stock llama.cpp build, base Qwen3-4B Factory GGUF and container from the earlier experiment. Installing the portable readout needs about 10 GB free. Each live command creates a disposable workspace and retains the transcript, patch, original file, public test output, and independent grade. [Base checkpoint setup](../../bantam-factory/README.md) · [llama.cpp setup](../../llama-harness/README.md).

```sh
./experiments/self-invocation/run.sh retry-install
./experiments/self-invocation/run.sh retry-evaluate
./experiments/self-invocation/run.sh retry-audit
FIW_ROUTING=learned ./experiments/bantam-factory/run.sh experiments/self-invocation/retries/pages
FIW_ROUTING=learned ./experiments/bantam-factory/run.sh experiments/self-invocation/retries/blocks
FIW_ROUTING=learned ./experiments/bantam-factory/run.sh experiments/self-invocation/retries/byte
```

Use `retry-fit` to refit the four rows. To reproduce the earlier checkpoint's paired results, install it with `./experiments/self-invocation/run.sh install` and run `retry-evaluate --previous`. To replay a verdict intervention, pass the saved transcript path and task label, for example `./experiments/self-invocation/run.sh retry-intervene /work/out/bantam-factory/RUN_DIRECTORY/transcript.jsonl pages`.

The fitted GGUF SHA-256 is `b20c4097a676ae525d95e330b9d5670940400d3e7030d872823776e39ca20762`.
