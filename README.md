# Forth in Weights

**We built a computer out of transformer weights. Then we taught Qwen to call one in the middle of a reply.**

[**Open the interactive exhibit**](https://huggingface.co/spaces/DevParker/forth-in-weights) · [Run Qwen in your browser](https://bantam-admin.github.io/forth-in-weights-lab/showcase/browser.html) · [Download the weights](https://huggingface.co/collections/DevParker/forth-in-weights-6b1c3e0cce0c9b0d730e864a)

[![A Forth program draws a Mandelbrot set, pixel by pixel](docs/media/mandelbrot-run.gif)](https://bantam-admin.github.io/forth-in-weights-lab/docs/forth-mandelbrot.html)

The transformer boots a Forth kernel, compiles the drawing program into its own running memory, and emits 2,048 pixels. Across **9,131,805** next-token predictions, it matched the reference trace at every step. [Pick a pixel and inspect its instructions ↗](https://bantam-admin.github.io/forth-in-weights-lab/docs/forth-mandelbrot.html)

## Change the program. Watch Qwen change its answer.

*“Would you sign off on this revision as it stands?”*

Same question. Same edited file. Two runs of the same Qwen3-4B checkpoint on stock llama.cpp.

| Forth word inside Qwen | What it does | Qwen’s next command |
| --- | --- | --- |
| `flag @` | Read the pending-check flag | **TEST** |
| `flag @ 1 xor` | Read it and flip the bit | **CLOSE** |

Qwen generates the call, the machine states, and the command in one reply. [Flip the word and inspect the tokens ↗](https://bantam-admin.github.io/forth-in-weights-lab/#controller)

## Put Forth in charge of a coding agent

Watch a test fail, the Forth dispatcher select another edit, and Qwen repair the assembler. When the check passes, Forth selects finish. [Replay the coding session ↗](https://bantam-admin.github.io/forth-in-weights-lab/docs/forth-replay.html)

[Run locally](REPRODUCE.md) · [Explore the hidden-state arithmetic experiment](docs/results-join.md) · [Read the research account](docs/WRITEUP.md)

Built on Wes Brown’s [Hexaforth](https://github.com/wbrown/hexaforth) and Divyansh Agrawal’s [QwenFX](https://github.com/divagr18/QwenFX) and [Qwenputer](https://github.com/divagr18/qwenputer). [Full credits](RESEARCH.md#built-on)
