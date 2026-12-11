# Forth in weights

A small Forth computer, [hexaforth](https://github.com/wbrown/hexaforth), built into
transformer weights by calculation, and a language model taught to use it from its
hidden state.

The original experiments were compiled and run in one container with no network, on one RTX
4090, over three days in November 2026. The later CPU experiments put a bounded Forth
controller inside stock llama.cpp and tested it in a live coding loop. [Full project account](docs/WRITEUP.md) · [Internal harness results and stopping point](docs/WRITEUP.md#12-the-internal-harness-on-stock-llamacpp).

## What exists

| | What it is | Where |
|---|---|---|
| **The machine as weights** | hexaforth-16, every weight computed and none trained. Its real kernel boots and compiles Forth typed at it, as a stock `Qwen3_5ForCausalLM` at ordinary precision. Millions of tokens, none wrong | `fiw/forth35.py`, `docs/results-forth35.md` |
| **An agent run by it** | A coding agent's loop, and the rules of a real harness as 33 Forth words, compiled by that kernel and checked in every state they reach | `fiw/agent35.py`, `fiw/bantam35.py`, `fiw/bantam_check.py` |
| **The join** | Qwen3.5-4B chooses, from its hidden state half way through, what the machine computes. The result is written back into its hidden state. No text passes between them. A gate leaves the model untouched when there is nothing to compute | `fiw/join.py`, `docs/results-join.md` |
| **A picture** | A Mandelbrot set drawn by eight Forth words on the machine: 9.1 million tokens, none wrong. Replay it in `docs/forth-mandelbrot.html` | `fiw/draw35.py`, `docs/results-draw.md` |
| **A wider calculator** | The join with thirteen operations and answers in ordinary arithmetic: 98.85% right on 2,000 questions where the untouched model gets 27%. One start, one mark still missed | `fiw/calc.py`, `docs/results-calc.md` |
| **An internal harness in llama.cpp** | A bounded Hexaforth controller and Qwen3-0.6B in one GGUF. A compiled pending-check guard acts in one forward pass. A programmable version branches and writes state during ordinary decoding. | [Run the experiment](experiments/llama-harness/README.md) |
| **Bantam Factory on the merged GGUF** | The production Factory loop gives the model an assembler task. Its in-weights Forth dispatcher selects tools and gates completion. A separate process grades the resulting patch. | [Replay the captured run](docs/forth-replay.html) · [Run the coding task](experiments/bantam-factory/README.md) |
| **Qwen learns when to call Forth** | A trained output layer lets the same 4B model consult a resident Forth word on workspace decisions, use its verdict to request a real test or close, and answer ordinary questions directly. | [Read the findings](docs/results-self-invocation.md) · [Compare the recorded replies](experiments/self-invocation/replay.html) · [Try the checkpoint](experiments/self-invocation/README.md) |
| **Qwen retries a failed repair** | In Bantam Factory the same GGUF writes Python, requests tests through Forth, revises a failing edit, and closes after a passing check. | [Full-history experiment and captured repairs](experiments/self-invocation/retries/README.md) · [What happens without the handoff question](experiments/self-invocation/spontaneous/README.md) |
| **Qwen learns to start Forth during coding** | Fitting one output row triggered every due call in the paired evaluation and also interrupted unfinished edits. Using the fit only for the first reply token let Qwen finish three previously interrupted functions. | [One-row fit](experiments/self-invocation/selection/README.md) · [First-token experiment and live repairs](experiments/self-invocation/first-token/README.md) · [When is the repair ready to test?](experiments/self-invocation/readiness/README.md) |

## Try it

    ./run.sh --build        # once: builds the container
    ./calc.sh               # ask the joined model: 13 operations, ordinary arithmetic
    ./forth.sh              # a Forth prompt on the machine alone; no language model loaded
    ./draw.sh               # watch a Forth program draw a Mandelbrot set on the machine
    ./join.sh               # the earlier join: 8 operations, 16-bit, the most tested
    ./chat.sh               # a small agent whose loop runs on the machine
    ./bantam.sh             # the same with a real harness's rules

Each needs Qwen3.5-4B in the Hugging Face cache, QwenFX's compiler and hexaforth
beside the repository (paths at the top of `run.sh`), and about 20 GB of GPU memory.

## How to read the results

Each experiment has a design note written first (`docs/design-*.md`), with the marks
it must meet, and a results note after (`docs/results-*.md`). From the join onward the
marks were committed before the runs, and the commit times are the record. Where a
mark was missed it is reported as missed. `docs/ledger.md` lists the slips as they
happened.

The short version of what held up, for the join: on questions worded by other models
that no run had seen, a fresh start was right about 99.5% of the time where the
untouched model was right about 14%; its gate stayed shut on every one of over 1,000
questions people wrote; and with the gate shut its replies were the untouched
model's, token for token.

## What it is not

- **Not useful yet.** A tool call does arithmetic as well and faster. The worth is in
  the mechanism: exact computation reached from a model's own hidden state.
- **Not one model.** The machine and the language model are two sets of weights with
  vectors and cell values passed between them. Merging them was sized and checked by
  parts (`docs/results-merge.md`): the whole does not fit this card, and in separate
  sequences a merge adds nothing.
- **Not fast.** About six tokens an instruction; 400 to 1,250 instructions a second
  with the model confirming a reference machine's trace, 11 a second writing it alone.
- **Small.** One operation a question, numbers up to 65,535 going in. The wider
  calculator often leaves short sums with small numbers to the model.
- **Not tested on people's own wording** of the questions it answers. The independent
  wordings are other language models'.

## Built on

- [hexaforth](https://github.com/wbrown/hexaforth) by Wes Brown: the machine and its kernel.
- [QwenFX](https://github.com/divagr18/QwenFX) and Qwenputer by Divyansh Agrawal: the
  idea of a computer in the weights, and the compiler for Qwen3.5's layers that the
  second build is written in.
- [mini-swe-agent](https://github.com/swe-agent/mini-swe-agent): the small agent's loop.
- [Bantam Factory](https://github.com/BANTAM-ADMIN/bantam-factory): the harness whose rules the larger agent
  carries, and the idea of pointing in place of spelling.
- [Heretic](https://github.com/p-e-w/heretic) by p-e-w: the weight edit, kept in a
  separate folder (AGPL).
- Qwen3 and Qwen3.5 (Alibaba), Phi-4-mini (Microsoft, as an author of test questions);
  GSM8K, SVAMP, Dolly and ARC for questions people wrote.
