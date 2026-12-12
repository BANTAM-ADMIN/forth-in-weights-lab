---
license: apache-2.0
base_model: Qwen/Qwen3-4B
library_name: llama.cpp
pipeline_tag: text-generation
tags:
- gguf
- forth
- neurosymbolic
- llama-cpp
- research
---

# Forth in Weights · Qwen3-4B

**Looking for [Qwen Loves Golden Gate Claude](https://huggingface.co/DevParker/Qwen-Loves-Golden-Gate-Claude-4B-GGUF)?** That standalone GGUF adds a Forth-controlled activation patch to this checkpoint. [Compare the replies](https://huggingface.co/spaces/DevParker/forth-in-weights).

Ask Qwen whether a patch is ready. It can choose to call a Forth program inside its own weights, execute the instructions during decoding, and turn the result into its next command. Change the word while keeping the question and workspace event fixed, and the command can flip from `TEST` to `CLOSE`.

[Play the experiment in your browser](https://huggingface.co/spaces/DevParker/forth-in-weights) · [Source, runs and evidence](https://github.com/BANTAM-ADMIN/forth-in-weights-lab)

A [local Docker web UI](https://github.com/BANTAM-ADMIN/forth-in-weights-lab/tree/main/live) lets you try fresh sign-off questions and edit the Forth word.

## Run the actual weights

The recorded backend is the stock CPU build of [llama.cpp at 779b413](https://github.com/ggml-org/llama.cpp/tree/779b413a673d8c05b3be7c7108bf5d5e45841f9b). With its `llama-server` on your path, install the Hugging Face CLI and run:

```sh
hf download DevParker/Forth-in-Weights-Qwen3-4B-GGUF forth-self-invoking-4b-f16.gguf --local-dir .
llama-server -m forth-self-invoking-4b-f16.gguf -ngl 0 -c 512 -np 1 --port 8080
```

In a second terminal:

```sh
git clone https://github.com/BANTAM-ADMIN/forth-in-weights-lab.git
cd forth-in-weights-lab
python3 examples/ask_controller.py --event edited
python3 examples/ask_controller.py --event checked
python3 examples/ask_controller.py --event edited --word 'flag @ 1 xor'
```

The client supplies the program, the event history and the question. The model supplies the intermediate states and verdict. For the default word and question, look for `run TEST` after an edit and `done CLOSE` after a check. The third command flips the edited verdict. The client prints the generated states and performs no file or shell operations.

## Inside the checkpoint

An extra Qwen3 block fetches one of eight instruction slots from the prompt and reads the latest flag write using attention. Its feed-forward weights implement the instruction transitions. Each generated state token carries the next instruction position and up to two Boolean stack values. A store can affect a later invocation when its original token history is retained. Four fitted output rows teach Qwen when to emit the call token and how to act on the verdict. On 12 held-out handoff questions asked under two receipt histories it produced the expected trace and command in 24/24 cases, and answered directly on 24/24 informational cases. Changing only the returned verdict reversed the next command in six of six interventions.

These are paired, authored prompts in a two-command workspace protocol. The Mandelbrot uses the project's separate [16-bit Forth processor](https://huggingface.co/DevParker/Forth-in-Weights-16bit).

[Self-invocation trials](https://github.com/BANTAM-ADMIN/forth-in-weights-lab/tree/main/experiments/self-invocation) · [Model builder](https://github.com/BANTAM-ADMIN/forth-in-weights-lab/blob/main/experiments/llama-harness/build_model.py) · [How it works](https://github.com/BANTAM-ADMIN/forth-in-weights-lab/blob/main/docs/WRITEUP.md)

## File and attribution

F16 GGUF. SHA-256 for `forth-self-invoking-4b-f16.gguf`:

```text
3d2b251329a98e64a32284cfd78a57df5a0d487ecb2fe0f386a326a61bf30dfe
```

Derived from [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B), with added controller weights, vocabulary and fitted output rows. The original Qwen weights are distributed under Apache 2.0. The included LICENSE reproduces the upstream license. This release includes the combined GGUF and its embedded tokenizer.
