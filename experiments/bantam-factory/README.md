# Bantam Factory with a Forth dispatcher in the model

This experiment runs the production Bantam Factory agent loop against one local GGUF. The checkpoint contains both Qwen and a bounded hexaforth instruction decoder. A Forth word selects the next tool class. The language model that writes the code and summaries lives in the same file and runs in the same unmodified llama-server process.

One task repairs runtime address validation in the three branch encoders. The other adds `branch_target(word)` to a disposable copy of `fiw/asm.py`. Public unit tests exercise the encoders and invalid inputs. The repair tests also launch Python with assertions disabled. After Factory exits, a fresh offline container loads only the candidate module, its original, and a private grader. The decoder grader checks every 16-bit word, six out-of-range integers, and the syntax trees of the existing definitions. The repair grader checks every valid address for every encoder, invalid addresses, and the other definitions in both interpreter modes. The resulting patch applies to the original project path.

## Observed runs

[Open the interactive replay](../../docs/forth-replay.html) to follow the eight-turn Qwen3-4B repair, inspect each decoded stack, and compare how failed and passing checks change the next tool. The file opens offline in a browser.

| Task and worker | Factory turns | Independent result |
|---|---:|---|
| Repair branch-address validation, Qwen3-4B with native Factory JSON | 8 | Passed 24,576 valid encodings and 24 invalid-address cases in each of regular and optimized Python. All other definitions were preserved. |
| Add a branch decoder, Qwen3-0.6B with the function adapter | 4 | Passed all 65,536 instruction words and six out-of-range inputs. A second run produced the identical patch. |
| Repair branch-address validation, Qwen3-0.6B with the function adapter | 4 | Passed the same repair grader. A second run produced the identical patch. |
| Add a branch decoder, Qwen3-4B with native JSON in the initial prompt configuration | 12 | Passed the public tests and all decoder inputs. The independent grader rejected a collateral change to the existing encoder. |

In the native 4B repair, the model first rewrote the assertion as another assertion. The next edit introduced a Python indentation error. Both checks returned exit 1. The Forth dispatcher selected another edit after each failure. The third edit passed, whereupon Forth selected finish. All 97 live Forth tokens across 13 calls matched the native C VM. Inspect the [model’s patch](checked-branches/fix.patch), [full tool transcript](checked-branches/native-run.jsonl), and [evidence for all seven reported configurations](evidence.json). The other model-written addition is available as a [separate patch](branch-target.patch).

In the veto-only decoder run, the controller refused eleven premature finishes and an edit that targeted the wrong path before a successful read. The worker exhausted its twelve turns. Across these single-task trials the choice of worker prompt and edit interface affected whether the correct Forth decision led to a correct patch.

## Run it

From the repository root, with the existing llama-harness image, CPU build, and GGUF:

```sh
./experiments/bantam-factory/run.sh
```

The launcher uses Node 22 from `PATH` and exports Factory revision `956ca30b8457bdc178d095b34a6d95b4332f311c` from the local Bantam checkout. Set `BANTAM_FACTORY` to a checkout containing that revision and its installed dependencies. Set `NODE_BIN` to choose a Linux Node binary compatible with the container. The original 0.6B checkpoint and image can be built with [the llama.cpp experiment](../llama-harness/README.md).

For the 4B checkpoint, the builder expects Qwen3-4B snapshot `1cfa9a7208912126459214e8b04321603b3df60c` in the Hugging Face cache. Allow about 20 GB of temporary space under `out/` and 10 GB for the final GGUF on the artifact volume.

```sh
./experiments/bantam-factory/build-4b.sh
FIW_ARTIFACTS=/media/deveraux/STORAGE/forth-in-weights/bantam-4b \
  FIW_EDIT_MODE=native ./experiments/bantam-factory/run.sh experiments/bantam-factory/checked-branches
```

Each run prints its own directory under `out/bantam-factory/`. It contains the baseline failure, exact task, complete JSONL transcript, source diff, independent grade, and a token-by-token comparison against hexaforth’s C VM. The C oracle runs after the worker has exited. Success requires Factory to accept completion, Factory's public verifier to pass, Forth to authorize release, and the separate grader to pass. The checked-in [evidence](evidence.json) records observed outcomes.

## Who controls a turn

1. The host reports the kind of the last observed event and factual receipts. It hashes the file around tool execution and obtains the test exit status from Factory's executor. A mutation invalidates the preceding test receipt.
2. The adapter encodes the two bits of the observed event type as literals in the router’s hexaforth word. It sends that bytecode, the receipt history, and an explicit `Action` trigger to the stock completion endpoint. The GGUF greedily emits eight program-counter/stack states and a halt verdict. Its two-bit stack at PC 6 selects read, replace, shell, or finish. With the same verifier bytecode, a failed check selects another edit and a passed check selects finish. The host binds the returned class to its Factory verb.
3. Factory's active grammar and workspace policies still apply. If Factory has temporarily masked the requested verb, its native grammar governs that turn. At execution an additional in-weights word gates edits on a successful read of the authorized target. It gates finish on both a real change and a passing check since the latest mutation. In these Boolean guard words the ordinary token ` run` authorizes the proposal and ` done` vetoes it. The same guard checks final release.
4. In `FIW_EDIT_MODE=native`, Qwen generates the native action JSON, including its exact-match edit. The default function adapter supplies the requested signature and sends Qwen's generated Python body as a Factory replacement. On failed tests it can give the same model a separate diagnosis pass. File paths, edit anchoring, and JSON quoting for that adapter are host services. For a repair without a signature, the default edit prompt supplies the current file and tool feedback and asks for native JSON.
5. `FIW_ROUTING=veto` lets Factory and the model choose tools directly while retaining the in-weights execution and release gates. Every mode first runs twelve controller probes through the actual GGUF.

Factory's JavaScript owns prompt assembly, retries, tool I/O, turn budgets, and its own completion checks. The host explicitly invokes the Forth controller in separate requests to the same model. This experiment measures a single-file task protocol. It uses the eight-word Boolean VM from [the GGUF experiment](../llama-harness/README.md). The separate [33-word Forth port](../../fiw/bantam35.py) targets the larger Qwen3.5 machine.

The [learned invocation experiment](../self-invocation/README.md) starts from the same 4B file and trains Qwen to choose when to initiate Forth. Its [captured handoff](../self-invocation/replay.html) follows the prepared assembler fix through a real test run and completion.

## Give it another task

Pass a task bundle directory to `run.sh`. Use the local [task manifest](task.json) as the example. Its `source` names a Python file relative to this repository. Its `request` supplies the behavioral specification. An optional `signature` names a top-level function for the function adapter. It adds a missing function or replaces exactly the existing definition identified by Python’s AST. Tasks without a signature use native edit JSON. Include a failing public Python unittest file named by `test`, plus a separate `grade.py`. The grader can read the candidate at `/task/<source basename>` and its starting version at `/original.py`. The worker sees the public tests. The grader first becomes available in the grading container. Each run copies the source into a new workspace.

