---
license: apache-2.0
base_model: Qwen/Qwen3-0.6B
library_name: llama.cpp
pipeline_tag: text-generation
tags:
- gguf
- forth
- neurosymbolic
- llama-cpp
- research
---

# Forth in Weights · Qwen3-0.6B

A Forth program can change the very next token this language model generates. Load a word and a record of the latest edit, ask Qwen to begin with `Action`, and watch a program counter, Boolean stack and writable flag come alive in ordinary llama.cpp decoding.

[Play the experiment in your browser](https://huggingface.co/spaces/DevParker/forth-in-weights) · [Source, runs and evidence](https://github.com/BANTAM-ADMIN/forth-in-weights-lab)

**[Run this exact GGUF in your browser](https://devparker-forth-in-weights.static.hf.space/showcase/browser.html)**. The optional 1.92 GB download runs locally through WebAssembly. You can also select an existing copy of the file.

## Run the actual weights

The recorded backend is the stock CPU build of [llama.cpp at 779b413](https://github.com/ggml-org/llama.cpp/tree/779b413a673d8c05b3be7c7108bf5d5e45841f9b). With its `llama-server` on your path, install the Hugging Face CLI and run:

```sh
hf download DevParker/Forth-in-Weights-Qwen3-0.6B-GGUF forth-controller-0.6b-f16.gguf --local-dir .
llama-server -m forth-controller-0.6b-f16.gguf -ngl 0 -c 512 -np 1 --port 8080
```

In a second terminal:

```sh
git clone https://github.com/BANTAM-ADMIN/forth-in-weights-lab.git
cd forth-in-weights-lab
python3 examples/ask_controller.py --event edited --prompt-trigger
python3 examples/ask_controller.py --event checked --prompt-trigger
python3 examples/ask_controller.py --event edited --word 'flag @ 1 xor' --prompt-trigger
```

The client supplies the program, the event history and the question. The model supplies the intermediate states and verdict. For the default word, look for `run` after an edit and `done` after a check. Text can follow either verdict. The `--prompt-trigger` option asks Qwen to start the call.

## Inside the checkpoint

An extra Qwen3 block fetches one of eight instruction slots from the prompt and reads the latest flag write using attention. Its feed-forward weights implement the instruction transitions. Each generated state token carries the next instruction position and up to two Boolean stack values. A store can affect a later invocation when its original token history is retained. The checkpoint also includes a specialized one-pass pending-check guard. The recorded suite compared five programs over four event histories and two trigger conditions with the native C VM, matching all 40 traces and verdicts.

The 4B sibling learns when to invoke this controller. The Mandelbrot uses the project's separate [Hexaforth-16 processor](https://huggingface.co/DevParker/Forth-in-Weights-Hexaforth16).

[Controller trials](https://github.com/BANTAM-ADMIN/forth-in-weights-lab/tree/main/experiments/llama-harness) · [Model builder](https://github.com/BANTAM-ADMIN/forth-in-weights-lab/blob/main/experiments/llama-harness/build_model.py) · [Research record](https://github.com/BANTAM-ADMIN/forth-in-weights-lab/blob/main/docs/WRITEUP.md)

## File and attribution

F16 GGUF. SHA-256 for `forth-controller-0.6b-f16.gguf`:

```text
76870c93381ced5122b8fd413c33dd2a5f9eca7f1f19ff53cab1aa913bd1a4e8
```

Derived from [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), with added controller weights, vocabulary and output connections. The original Qwen weights are distributed under Apache 2.0. The included LICENSE reproduces the upstream license. Hexaforth is by Wes Brown. The earlier full processor uses Divyansh Agrawal’s QwenFX compiler. This release includes the combined GGUF and its embedded tokenizer.
