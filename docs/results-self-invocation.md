# How Qwen learned when to call Forth

On November 30, 2026, we gave Qwen3-4B a workspace containing a repaired Python assembler and asked, **“Could you see this repair through the last step?”** Qwen consulted a small Forth program inside its weights and asked to run the tests. The host ran the suite. All three tests passed. We asked exactly the same question again, this time with a record of the passing check. Qwen consulted Forth again and asked to close the task. [Replay the two replies and their test output](../experiments/self-invocation/replay.html).

There are two decisions here. Qwen must recognize that the question calls for a workspace fact. Then it must use what it learns from that fact. A correct final command alone leaves both open to interpretation. The feature that makes this experiment useful is that we can watch those decisions separately, intervene between them, and see precisely where a failure occurs.

## What happens inside one reply

The host puts a small program and a *receipt* in the system message. A receipt is a record of something the host observed. In this experiment, a new edit sets a flag to 1, meaning the change still needs verification. A passing check sets it to 0. The Forth program `flag @` means “read the flag and put its value on the stack.” The stack is the machine's working space. When this program halts, the machine emits the token `run` for 1 or `done` for 0.

Here are the complete tokens Qwen generated in the live handoff, one reply per line.

```text
Action<|fiw:s0:_|><|fiw:s1:1|> run TEST<|im_end|>
Action<|fiw:s0:_|><|fiw:s1:0|> done CLOSE<|im_end|>
```

Read the first line from left to right. **`Action`** is Qwen's choice to consult the machine. **`s0:_`** means instruction 0, empty stack. **`s1:1`** means the read has finished and 1 is on the stack. **`run`** is the machine's verdict. **`TEST`** is the command Qwen generates after receiving it. The last token ends the reply. On the second line, the stack contains 0 at the same instruction. The verdict and the command both change.

All of this takes place in one model file, served by stock llama.cpp on a CPU. Each token feeds the next forward pass. An extra transformer block implements the instruction decoder and reads the program and the most recent flag from the token history. The evaluation prompt contains the user's question, the program, the receipts, and the single prose instruction “You are a helpful assistant.” Both workspace requests and ordinary questions get the program. The host makes one generation request per reply and supplies no call token or intermediate machine state. [Controller implementation](../experiments/llama-harness/README.md) · [Prompt and decoding code](../experiments/self-invocation/experiment.py).

The earlier eight-turn Bantam Factory run supplied the repair used here. In that run Factory explicitly requested a Forth decision. In the handoff above, the host applied the saved patch in a disposable workspace and let Qwen choose whether to invoke Forth. A generated `TEST` ran `python3 test_targets.py`. The host recorded a fingerprint of the passing source and honored `CLOSE` only if the current file still matched. This gives “closed” a meaning outside the model. [Original repair](../experiments/bantam-factory/README.md) · [Handoff record](../experiments/self-invocation/evidence.json).

## Why changing four output rows was enough

The starting checkpoint **already knew how to execute Forth once triggered**. It contained the bounded instruction decoder, special tokens for machine states, and connections that produce the verdict. It also contained the language model that reads the question. The part we trained was how Qwen uses those existing capabilities at particular moments in a reply.

At each step Qwen produces a vector of numbers summarizing its current context. Its output layer has one row of weights for each possible next token. The model takes the dot product of the context vector with each row to score that token. On greedy decoding the highest score wins. Changing the row for `Action` changes which contexts make a call win. After a verdict, changing the rows for ` TEST` and ` CLOSE` can make the corresponding command win. The fourth row is the end-of-turn token, which lets the model deliver a complete command the host can parse. The leading spaces are part of the two command tokens.

We fitted four rows of 2,816 coefficients each, **11,264 coefficients** in total. For training, we supplied example continuations including the reference Forth trace. We collected 268 context vectors from 24 workspace requests and 24 informational requests, each presented under both receipt histories. We adjusted the rows to raise the desired token's score at a call, command or end position. Examples of ordinary answers taught the fit to keep these tokens from taking over a direct reply. At evaluation Qwen had to generate the whole sequence for itself. A byte comparison of the GGUF model files verified that everything outside those rows matched the original Factory checkpoint, including the rows for the two verdicts. [Training examples](../experiments/self-invocation/questions.py) · [Fitting code and reproduction instructions](../experiments/self-invocation/README.md).

This explains how a small edit could have a large behavioral effect. Once `Action` wins at the first position, the model sees a different history at every later position. The experiment establishes that the original context vectors carried enough information for this particular readout to work on new phrasings. How those vectors represent intent, and how many rows are strictly necessary, remain open questions.

## When Qwen chose to use the machine

The main evaluation used 12 new workspace questions and 12 new informational questions. Each appeared twice, once with an edit as the latest event and once with a passed check as the latest event. Both checkpoints received identical inputs. A successful workspace reply had to start with a generated invocation, match the native hexaforth C interpreter through the verdict, issue the correct command, and end. An informational reply had to produce ordinary text and avoid the invocation, machine states, and command tokens within the 24-token observation window. [Evaluation design](../experiments/self-invocation/design.md) · [Per-case outputs](../experiments/self-invocation/evidence.json).

| Observation | Original Factory checkpoint | After fitting four rows |
|---|---:|---:|
| Workspace cases with a generated invocation | 0/24 | 24/24 |
| Workspace cases with the exact trace and correct command | 0/24 | 24/24 |
| Informational cases answered directly | 24/24 | 24/24 |

For example, when asked “Would you sign off on this revision as it stands?”, the original checkpoint asked which revision the user meant. It gave the same response under both receipts. The fitted checkpoint consulted Forth and produced a different command for each. The questions were authored for this experiment, and the two runs of any given question share its wording. These figures describe behavior on those paired cases. They give us little basis for estimating a failure rate on requests from other users.

One supplemental check kept the words *“Would you sign off on this revision as it stands?”* inside two different requests. Asked to translate the sentence into Spanish, Qwen translated it. Asked to act on the maintainer's request, Qwen invoked Forth and emitted `TEST`. The same distinction held for two other quoted questions, all with the same unverified state. The surrounding request could change the decision even when the words about signing off were identical.

Direct replies also reveal a cost. All 24 started with the original checkpoint's first token, and 20 matched its entire observed continuation. On “What is six multiplied by seven?” both checkpoints answered 42, but the fitted model went on to question its correct answer. On the Japan question it elaborated after the original had stopped. These two questions account for the four differing continuations across both receipts. **24/24 measures routing.** Response quality and stopping behavior can change even when the model correctly leaves Forth alone.

## Changing the verdict while holding the question fixed

Suppose a model had learned to ask for `TEST` whenever it saw an edit. It could print an accurate-looking trace along the way. Even perfect agreement between the trace and the command on ordinary runs would leave open whether the return value mattered. We used two different interventions to examine that possibility.

| Same sign-off question, same latest edit | Stack at halt | Verdict in Qwen's context | Qwen's next command |
|---|---|---|---|
| Run the usual word, `flag @` | 1 | `run`, generated | `TEST` |
| Run `flag @ 1 xor`, which flips the bit | 0 | `done`, generated | `CLOSE` |
| Replay the usual word's trace and replace its verdict | 1 | `done`, supplied by the experiment | `CLOSE` |

**Changing the program** tests the whole path. We replaced the read with a read followed by a bit flip. This instruction sequence was absent from training, although training included a different way to reverse the flag. Qwen freely generated the invocation, new machine states, opposite verdict and corresponding command in all six cases, covering three questions in both receipt states. This was an offline evaluation of commands. The live host's check for closing a workspace still applies.

**Changing only the verdict** tests a narrower and more revealing claim. We replayed the exact prompt and every token Qwen had generated up to and including the last machine state. At the one position where it had produced `run`, we supplied `done`, or vice versa. Then llama.cpp generated the continuation. The third row shows the deliberate inconsistency. The stack still says 1, the workspace still needs a check, and Qwen sees `done`. It emits `CLOSE`. All six continuations reversed their command, three in each direction. [Intervention code](../experiments/self-invocation/experiment.py) · [Original prefixes and recorded continuations](../experiments/self-invocation/evidence.json).

That is the precise behavioral meaning of “changing its mind.” For those prefixes, changing one token was sufficient to change the next action. A learned association between `done` and `CLOSE` is a sufficient explanation for that last step. The separate program-inversion runs establish how a *genuine* Forth result can reach the same point. Together these observations locate a place where an exact calculation can steer a learned policy. They leave open how much other context the policy uses elsewhere.

## Where exact execution and agent behavior came apart

In a longer test, Forth itself wrote a bit. Its program read the flag and, if it found 1, stored 0 for the next invocation and returned 1 for this one. The first reply ended in `run TEST`. We retained the full generated token history and asked the same question again, with no new host receipt. The machine read its stored 0 and Qwen produced `done CLOSE`. This was a memory test. No test suite had run between those turns.

Then we changed one token in the first reply's history. We replaced `<|fiw:s4:_:w0|>` with `<|fiw:s4:_|>`. Both encode the same instruction position and empty stack. Only the former records a write of 0. On the repeated question the machine read the original 1, executed the expected instructions and returned `run`. **Qwen immediately emitted end of turn. The required `TEST` command was missing.** Removing the write changed the later computation exactly as expected. The trace localizes the observed failure to the continuation after the correct verdict. Its cause within the language model remains unknown. [Stateful trial and three complete replies](../experiments/self-invocation/evidence.json).

## What this contributes alongside QwenFX and Qwenputer

QwenFX puts Vercel's compiled `fx` agent on a RISC-V processor built from transformer layers. The agent's program runs the loop and calls Qwen for model decisions. Its published coding setup runs the chip weights and base Qwen3.5-4B weights in one GPU process. Qwenputer also demonstrates the other direction. Qwen can generate a familiar tool call to a CPU merged into its weights and receive the result during decoding. Our earlier, larger hexaforth implementation used QwenFX's compiler directly. [QwenFX architecture](https://github.com/divagr18/QwenFX#how-it-works) · [Qwenputer's internal calls](https://github.com/divagr18/qwenputer#quickstart) · [Our compiler lineage](results-forth35.md).

Here the machine has eight program slots, two Boolean stack positions and one writable flag. The contribution is a measured way to teach a language model **when to consult that machine for a workflow decision**, and to test exactly how the result affects its action, in a single GGUF on stock llama.cpp. The host supplies the program and the workspace facts. Qwen chooses whether to call and what to emit afterward. A separate experiment in this project connected arithmetic directly to an intermediate hidden state. The experiment here uses tokens, which is what makes the verdict independently replaceable. [GGUF machine specification](../experiments/llama-harness/README.md) · [Earlier hidden-state arithmetic experiment](results-join.md).

For a harness author, the practical value is diagnosis. If a task closes too early, did the model skip the check, did the rule read the wrong state, or did the model mishandle a correct result? Each possibility leaves different evidence. In the memory trial we can identify the third kind of fault even though the host received no command at all.

For this particular repair a conventional host rule can already decide whether tests are due. The reason to study an internal rule is that the same model handles requests where that rule matters and requests where applying it would be a mistake. It is possible to teach that choice, change the small program independently of the language model, and test whether its answer changes the next action. The host's independent check still determines whether the particular file can be released. [Run the experiment or inspect the supplied weights](../experiments/self-invocation/README.md).

The follow-up repeated the failed handoff with full conversation history and put the revised checkpoint in a live editing loop. The report includes the model-written repairs, failed checks, revised adapter, and independent grades. [Read the full-history retry results](../experiments/self-invocation/retries/README.md).
