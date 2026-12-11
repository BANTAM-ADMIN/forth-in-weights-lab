# A Forth controller inside llama.cpp decoding

A single Qwen3-0.6B GGUF can use one of two in-weights implementations of a pending-check guard. The language model generates the ordinary token `Action`. The following forward pass reads the most recent edit or check event from the attention cache.

* **Specialized guard.** Two feed-forward units implement the compiled Forth word `flag @ if 1 else 0 then`. That forward pass selects the ordinary token ` run` or ` done`. No machine tokens are generated.
* **Programmable controller.** One extra stock Qwen3 block fetches an instruction from an eight-word ROM carried in the prompt. Each decode produces a special token containing the next program counter and Boolean stack. A store token also updates the flag that later instructions and invocations can read. At halt, a single stack value selects the action. Qwen can continue generating ordinary text.

Both use unmodified upstream llama.cpp. The host supplies a program and tool events. After that, the server tokenizes the conversation and generates the entire reply. The reference VM is used to build and test the experiment and the chat server loads only the GGUF.

## Try the built artifact

From the repository root, run these commands. The launcher starts a CPU-only llama-server in the project container and sends one ordinary chat request.

```sh
./experiments/llama-harness/run.sh --inline --events edited --raw
./experiments/llama-harness/run.sh --inline --events checked --raw
./experiments/llama-harness/run.sh --word 'flag @ if 0 flag ! 1 else 0 then' --events edited --raw
./experiments/llama-harness/run.sh --word 'flag @ 1 xor' --events checked
```

Omit `--raw` to see the normal chat response. In trace view, `<|fiw:s4:_:w0|>` means the PC is 4, the stack is empty and the instruction just wrote 0 to the flag. A normal chat renderer hides these special tokens. If a client rebuilds a conversation from displayed text, it must retain the original token history or a saved inference state to preserve such writes across turns.

The checkpoint is in `/media/deveraux/STORAGE/forth-in-weights/llama-harness/harness.gguf` on the development machine. To try it in another compatible llama.cpp installation, load that file in llama-server. Pass the JSON from `./experiments/llama-harness/run.sh --inline --events edited --request` to its `/v1/chat/completions` endpoint. The request includes the operating mode and the event in the system message. The user message carries the same text for both events.

The specialized path also works from the stock completion binary. Set the event to `checked` in the same command to switch the next token from ` run` to ` done`.

```sh
./experiments/llama-harness/container.sh out/llama-harness/build/bin/llama-completion \
  -m /artifacts/harness.gguf -no-cnv -p '[fiw:inline][fiw:edited]Action' \
  -n 1 --temp 0 --no-display-prompt --no-warmup -c 128 -t 4
```

## Build and reproduce

```sh
./experiments/llama-harness/setup.sh
./experiments/llama-harness/container.sh python experiments/llama-harness/trial.py
```

The setup script fetches llama.cpp revision `779b413a673d8c05b3be7c7108bf5d5e45841f9b` into the repository's ignored `out/llama-harness` directory. It builds the server, a text-only baseline GGUF and the controller GGUF. Downloads for the source and Docker image happen during setup. Compilation, model conversion and all inference run inside containers with networking disabled after image setup.

The build uses the existing Qwen/Qwen3-0.6B snapshot `c1899de289a04d12100db370d81485cdf75e47ca`. The C oracle uses the hexaforth clone from the main project. Override the defaults with `HF_HUB_CACHE`, `QWEN_SNAPSHOT`, `HEXAFORTH` or `FIW_ARTIFACTS`. Allow roughly 6 GB for the model files. The measured backend was x86 CPU, F16 GGUF and greedy decoding. The full per-case outputs from a rerun go into `out/llama-harness/results.json` and `routing.json`.

## What is in the weights

The model builder widens the pretrained residual from 1,024 to 1,280 channels, pads the original projections and rescales their normalization weights. The added layer uses two attention reads. One finds an instruction by address. The other uses rotary position and an event key to select the newest flag write. A SwiGLU unit for each supported combination of state and fetched instruction produces the next state. The output projection connects a successful halt to the two action-token logits. The guard's two specialized units come from evaluating the fixed Forth word on its complete input domain at build time.

The instruction decoder uses the project's actual hexaforth-16 opcodes and single-instruction semantics. The programmable target has eight instruction slots including halt, a two-deep stack holding 0 or 1, and one writable Boolean variable. Its assembler accepts `0`, `1`, `dup`, `and`, `or`, `xor`, `flag @`, `flag !`, `if … else … then` and `begin … until`. The target signals an out-of-range stack or PC with a fault token. Programs and events are model input and can be changed without rebuilding the GGUF.

This is a new bounded implementation. The project’s full processors and self-hosting kernel have a larger instruction and memory budget. This GGUF implements the pending-check experiment. Invocation uses the learned language model's choice to emit a designated token. A prompt can encourage that choice, and the generated action can be followed by imperfect prose. No filesystem or command execution is connected to this demo.

## Recorded run, November 30, 2026

The final F16 checkpoint is 1,924,662,048 bytes. Its SHA-256 is `76870c93381ced5122b8fd413c33dd2a5f9eca7f1f19ff53cab1aa913bd1a4e8`. The complete prompts or program/event settings, generated output, expected traces and separate routing observations are in [the run evidence](evidence.json).

| Check | Result |
|---|---|
| Five programs, four event histories, both supplied and Qwen-generated triggers | 40/40 traces and verdicts matched hexaforth's C VM |
| Twelve sampled Boolean programs, both inputs | 24/24 matched the C VM |
| Specialized guard, four event histories, both trigger conditions | 8/8 produced the correct ordinary token immediately |
| Forth store carried to a later turn, then overridden by a new edit | 2/2 |
| Distant event history and stack overflow/underflow | 4/4 |
| Ordinary chat endpoint, plus two unrelated questions with a program loaded | 4/4 |
| Eight greedy tokens without a loaded program, compared with base Qwen | 6/6 continuations identical |

The programmable example `flag @ if 0 flag ! 1 else 0 then` emitted `run` after an edit. In the trace it wrote 0 to the flag. The next invocation emitted `done` using the stored value. Reporting a new edit made it emit `run` again. The specialized example ran in two independent invocations of stock llama-completion and returned the single ordinary tokens ` run` and ` done`.

**When Qwen chose to invoke it.** With a coding-action convention in the system prompt, it invoked the controller on all three engineering questions. It answered the France question directly and incorrectly invoked the controller for “What is two plus two?” These five exploratory prompts measure routing separately from the 88 mechanical checks. The checks score the trace and the action prefix. Some free continuations repeated words or echoed the question; their full text is preserved in the evidence.

Two integration faults surfaced while building the experiment. Putting raw ROM tokens before the chat template sometimes caused an immediate end-of-turn token. The ROM now occupies a system message. The first export also omitted the new tokens from the GGUF tokenizer, so raw-ID tests passed while a normal chat request bypassed the controller. The builder now validates the tokenizer registry, and the trial exercises the stock chat endpoint.

The [Bantam Factory experiment](../bantam-factory/README.md) uses this controller to dispatch tools and gate completion during coding tasks on stock llama.cpp.
