# Forth in Weights

**We built a computer out of transformer weights. Then we gave a language model a way to call one in the middle of a sentence.**

[![A Forth computer in transformer weights and its recorded 64 by 32 Mandelbrot frame](docs/media/forth-in-weights.png)](https://huggingface.co/spaces/DevParker/forth-in-weights)

**[Open the interactive exhibit](https://huggingface.co/spaces/DevParker/forth-in-weights)** · **[Run Qwen on your browser’s CPU](https://bantam-admin.github.io/forth-in-weights-lab/showcase/browser.html)** · [Watch the Mandelbrot draw itself](https://bantam-admin.github.io/forth-in-weights-lab/docs/forth-mandelbrot.html) · [Replay a coding agent at work](https://bantam-admin.github.io/forth-in-weights-lab/docs/forth-replay.html) · [Download the 4B GGUF](https://huggingface.co/DevParker/Forth-in-Weights-Qwen3-4B-GGUF)

## Watch a program change Qwen’s mind

Ask *“Would you sign off on this revision as it stands?”* The question stays fixed. Qwen can initiate an internal Forth call, execute the loaded word, read the result, and issue its next command. These are real greedy decodes from the released 4B checkpoint on stock CPU llama.cpp.

| Latest event | Program inside the model | Forth returns | Qwen emits |
| --- | --- | --- | --- |
| File edited | `flag @` | `run` | **TEST** |
| Check passed | `flag @` | `done` | **CLOSE** |
| File edited | `flag @ 1 xor` | `done` | **CLOSE** |

Here is the first reply, including the machine states normally hidden by the chat renderer:

```text
Action<|fiw:s0:_|><|fiw:s1:1|> run TEST<|im_end|>
```

Change the **program** and the model generates a different trace. Change **only the verdict token** in the same recorded prefix and the next command flips in all six intervention trials. Four fitted output rows taught the 4B checkpoint to use this interface. The host supplies the workspace receipt and performs the requested I/O. [Compare the replies](https://bantam-admin.github.io/forth-in-weights-lab/experiments/self-invocation/replay.html) · [Inspect the intervention and its controls](docs/results-self-invocation.md)

## Watch Forth draw a Mandelbrot

[![Time-compressed recording of 2,048 points being emitted by the Forth kernel](docs/media/mandelbrot-run.gif)](https://bantam-admin.github.io/forth-in-weights-lab/docs/forth-mandelbrot.html)

This machine boots Wes Brown’s Hexaforth kernel. Type `: sq dup * ;` and the kernel compiles a new word into the transformer’s running memory. The drawing program uses that same mechanism to iterate a fixed-point Mandelbrot set and emit each escape count through a character port. The picture above is colored from those recorded counts.

| Drawing the frame | Recorded result |
| --- | ---: |
| Points emitted | **2,048** |
| Hexaforth instructions | **1,366,851** |
| Next-token predictions checked | **9,131,805** |
| Mismatches | **0** |
| Model time on the recorded GPU run | **19 min 49 s** |

For this long run, a reference VM proposes blocks of execution trace. The transformer predicts the next token at every position and the run stops on the first disagreement. You can also give the released processor a fresh program and let it generate all the way to halt on its own. [Scrub the drawing and inspect a pixel’s instructions](https://bantam-admin.github.io/forth-in-weights-lab/docs/forth-mandelbrot.html) · [Original frame capture](showcase/evidence/mandelbrot.json) · [Forth source](fiw/draw35.py)

## Watch the computer take the controls

The early agent puts the loop itself in Forth. Its kernel compiles a 33-word port of Bantam’s rules. A bounded check compared the rules against an independent description over **22,954 reachable states and 548,692 transitions**, with zero disagreements at the three-turn bound. The later Factory experiment connects a smaller in-weights dispatcher to a working coding harness. Follow the failed checks, revised assembler patch, and verified finish in the replay. [The Factory session](https://bantam-admin.github.io/forth-in-weights-lab/docs/forth-replay.html) · [Bounded check](docs/results-bantam35.md) · [Generated patch](experiments/bantam-factory/checked-branches/fix.patch)

There is also a hidden-state arithmetic interface. A learned head selects operands and an operation, Forth executes it, and the value is written back into Qwen halfway through its layers. On 1,000 questions generated from Phi-4-mini phrasings per start, three runs reached **99.5–99.7%** against **13.9–14.8%** for the untouched model. On a separate set of 56 eligible human-written word problems, the tested gate opened once. Both results help explain what the interface learned. [Architecture, interventions and results](docs/results-join.md)

## Download and run

[Browse the Hugging Face collection](https://huggingface.co/collections/DevParker/forth-in-weights-6b1c3e0cce0c9b0d730e864a).

| Artifact | What to try |
| --- | --- |
| [Hexaforth-16 · bfloat16 Safetensors](https://huggingface.co/DevParker/Forth-in-Weights-Hexaforth16) | The standalone processor used for the drawing. Generate a new program’s execution trace. |
| [Qwen3-4B · self-invoking F16 GGUF](https://huggingface.co/DevParker/Forth-in-Weights-Qwen3-4B-GGUF) | Ask the sign-off question. Change the event or the word and inspect the resulting command. |
| [Qwen3-0.6B · programmable F16 GGUF](https://huggingface.co/DevParker/Forth-in-Weights-Qwen3-0.6B-GGUF) | Ask Qwen to begin with `Action` and exercise a branch, flag write or the specialized pending-check guard. |
| [Qwen3.5-4B arithmetic adapters](https://huggingface.co/DevParker/Forth-in-Weights-Qwen3.5-4B-Join) | Connect Qwen’s hidden state to the eight-operation Forth dispatch word or the wider thirteen-operation calculator. |

The [browser lab](https://bantam-admin.github.io/forth-in-weights-lab/showcase/browser.html) runs the actual 0.6B F16 GGUF in WebAssembly. The [local web UI](live/README.md) serves the 4B model from Docker. For the command-line 4B demo, start the checkpoint with the Hugging Face CLI and a CPU build of llama.cpp:

```sh
hf download DevParker/Forth-in-Weights-Qwen3-4B-GGUF forth-self-invoking-4b-f16.gguf --local-dir .
llama-server -m forth-self-invoking-4b-f16.gguf -ngl 0 -c 512 -np 1 --port 8080
```

In another terminal:

```sh
git clone https://github.com/BANTAM-ADMIN/forth-in-weights-lab.git
cd forth-in-weights-lab
python3 examples/ask_controller.py --event edited
python3 examples/ask_controller.py --event checked
python3 examples/ask_controller.py --event edited --word 'flag @ 1 xor'
```

For a processor-only run, use the [Safetensors quickstart](https://huggingface.co/DevParker/Forth-in-Weights-Hexaforth16). The default example squares 37, adds 11, stores the result, fetches it, and halts with **1380** on the stack. The model supplies all 41 execution tokens. To build the kernel and reproduce the full GPU draw, see [the build instructions](REPRODUCE.md).

## The question this opens

A language model can carry an executable rule, decide to consult it and act on its return value. That gives us an unusually inspectable piece of an agent. When a repair goes wrong, we can ask which program ran, what it read, what it returned, and what Qwen did next. We can replay the same moment with one part changed.

The released GGUF controller has eight program slots, two Boolean stack positions and one writable flag. The full Forth processor, the hidden-state join and the later two-checkpoint first-token experiment are distinct builds. The repair studies include premature calls, a correct verdict followed by a missing command, and small tasks completed without invoking Forth. [Project account](docs/WRITEUP.md) · [64-bit processor results](docs/results-forth64.md) · [Readiness experiments](experiments/self-invocation/readiness/README.md) · [Research inventory](RESEARCH.md)

### Built on

Wes Brown’s [Hexaforth](https://github.com/wbrown/hexaforth), Divyansh Agrawal’s [QwenFX](https://github.com/divagr18/QwenFX) and [Qwenputer](https://github.com/divagr18/qwenputer), Alibaba’s [Qwen](https://huggingface.co/Qwen), [llama.cpp](https://github.com/ggml-org/llama.cpp), [mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent) and Bantam Factory. Model-specific attribution and license files accompany the downloads. [Original experiments and credits](RESEARCH.md)
