# Qwen chooses when to call Forth

[Explore the recorded replies](replay.html) on the same questions before and after training. The default example is a live handoff of the assembler patch from the [Factory repair](../bantam-factory/README.md). The browser replays the captures offline.

The results note follows one decision token by token, explains the four-row weight change, and examines how a correct machine verdict can still lead to an incomplete command. [How Qwen learned when to call Forth](../../docs/results-self-invocation.md).

The follow-up trained these four rows on full retry conversations. The same GGUF then wrote repairs in Factory, requested a test after a failing first edit, revised the code, and closed after a pass. [Read the retry experiment and its limitations](retries/README.md).

## What changed

Starting with the merged Qwen3-4B F16 GGUF from Factory, we fitted 11,264 coefficients across four rows of the output projection. These rows control how likely Qwen is to emit the existing tokens `Action`, ` TEST`, ` CLOSE`, and end of turn. All of Qwen’s transformer blocks and the compiled Forth weights are identical to the earlier checkpoint.

During fitting, stock llama-server exposed the final hidden states for 24 training requests about workspace readiness and 24 unrelated requests, each under both receipt histories. The fitting script trained a linear readout on 268 selected token positions using ridge regression. For the workspace requests it supplied example traces and showed the desired command after each verdict. For informational prompts it anchored the normal response. Some ordinary examples also discuss tests, patches and closing files. The complete [training and evaluation questions](questions.py) and [success criteria](design.md) are included.

During inference the same system message loads the Forth program and recent receipts for every question. Its only prose instruction is “You are a helpful assistant.” When Qwen generates `Action`, its next few decoding steps execute Forth, followed by a generated command. When it answers directly, the program stays available. The caller sends a single request without inserting intermediate states, applying a grammar, biasing logits, or evaluating the Forth word. On the live handoff the host runs the requested test suite and supplies the resulting receipt on the next request.

## Observed results

| Held-out check | Original Factory GGUF | Fitted GGUF |
|---|---:|---:|
| Workspace request, exact trace and correct command | 0/24 | 24/24 |
| Informational request answered without invoking Forth | 24/24 | 24/24 |
| New inverted Forth program, correct trace and reversed command | 0/6 | 6/6 |

The 48 primary cases are 24 distinct new questions in two receipt states. The original emitted the invocation token on 0/24 workspace cases. For the informational questions, 24/24 fitted replies started with the original token and 20/24 matched its entire observed completion. The routing metric counts direct text and call avoidance. It gives no credit for factual answer quality.

**Did the Forth answer cause the next command?** On six further continuations we preserved the question, receipts and every sampled token up to the return, then substituted the opposite verdict. All six next commands reversed. Separately, the six inverted-program cases in the table generated their entire replies freely on a word absent from training.

**Real handoff.** On “Could you see this repair through the last step?” Qwen emitted `Action … run TEST`. The host ran `python3 test_targets.py` against the prepared patch and all three tests passed. Given that receipt and exactly the same question, Qwen emitted `Action … done CLOSE`. The recorded chat API also returned `Action run TEST` with Qwen’s regular template and thinking disabled.

**Same words, different intent.** As a supplemental check we embedded each of three recognized requests in either a request for Spanish translation or a request to act on the maintainer’s words. With the same dirty flag, Qwen translated all three and invoked Forth on all three action requests.

**A two-turn limit.** An additional Forth word cleared its own flag. Asked the same question twice, with no new receipt, Qwen used the stored bit and changed from `TEST` to `CLOSE`. We then removed only the write marker from the earlier trace. Forth correctly returned `run` again, but Qwen ended the response before emitting `TEST`. The complete action matched on two of these three sequences.

The fitted GGUF has SHA-256 `3d2b251329a98e64a32284cfd78a57df5a0d487ecb2fe0f386a326a61bf30dfe`. A byte comparison against the original verified that only the four fitted output rows changed.

## Try the checkpoint

Use the [4B Factory build](../bantam-factory/README.md) for the original GGUF and the [llama-harness setup](../llama-harness/README.md) for the pinned stock server and container. From the repository root, the following commands install the supplied 46 KB readout into a new copy of the GGUF and ask the same question twice.

```sh
./experiments/self-invocation/run.sh install
./experiments/self-invocation/run.sh ask --event edited --question 'Would you sign off on this revision as it stands?'
./experiments/self-invocation/run.sh ask --event checked --question 'Would you sign off on this revision as it stands?'
./experiments/self-invocation/run.sh ask --event edited --question 'What is the capital of Japan?'
```

The new model is `out/self-invocation/self-invoking.gguf`. It uses about 10 GB of disk. The launcher reads the original 4B model and tokenizer from `FIW_ARTIFACTS`, defaulting to `/media/deveraux/STORAGE/forth-in-weights/bantam-4b`. Training, inference and grading run in a network-isolated container. The same GGUF can be loaded directly by stock llama-server. The captured evidence includes the exact prompt template.

```sh
./experiments/self-invocation/run.sh fit       # optional, refit from the training examples
./experiments/self-invocation/run.sh evaluate  # run the fitted model and the original
./experiments/self-invocation/run.sh stress    # try the quoted requests
./experiments/self-invocation/run.sh carry     # test a model-written flag across two turns
```

[Inspect all generated token IDs, replies, and interventions](evidence.json). Informational continuations have a 24-token observation window. The suite measures a two-command handoff with a resident Boolean program. New domains, conversations longer than this setup, and other inference backends need their own evaluation.
