---
library_name: transformers
tags:
- forth
- processor
- recurrent-memory
- neurosymbolic
- research
---

# Forth in Weights · 16-bit processor

A transformer that can boot a Forth kernel, compile a definition typed at its prompt, and execute it from its own running memory. The processor weights were calculated from a circuit using QwenFX. Programs enter through a boot record. The vocabulary encodes addresses, values and instruction boundaries.

[Watch the Mandelbrot it drew](https://huggingface.co/spaces/DevParker/forth-in-weights) · [Read the circuit](https://github.com/BANTAM-ADMIN/forth-in-weights-lab/blob/main/fiw/forth35.py)

## Run a new program

In a Python environment with PyTorch and Transformers supporting `Qwen3_5ForCausalLM` (release tested with torch 2.6.0 and transformers 5.23.0):

```sh
git clone https://github.com/BANTAM-ADMIN/forth-in-weights-lab
cd forth-in-weights-lab
python -m pip install 'transformers==5.23.0' torch
python examples/run_processor.py --value 37
```

The example supplies the boot record for a short program. The model generates every execution token through halt, including the store and fetch of `37² + 11`. The example checks the complete trace after generation. Expected stack: `[1380]`. It works on CPU or CUDA. The arithmetic wraps at 16 bits. No text tokenizer or remote model code is needed.

## The recorded Mandelbrot run

A 64 × 32 fixed-point image. The Forth kernel compiled the drawing words into memory and executed 1,366,851 instructions to draw the frame. A reference VM proposed stretches of trace. The transformer’s next-token choice agreed at all 9,131,805 drawing positions. The figure is the stream of escape counts emitted through the Forth character port. The recorded GPU model time for drawing was 1,188.7 seconds. [Frame and recording method](https://github.com/BANTAM-ADMIN/forth-in-weights-lab/blob/main/docs/results-draw.md).

## Artifact

2,844,955,264 parameters, bfloat16, hidden size 3,072, stock Transformers Qwen3.5 text architecture with a machine-token vocabulary. The export was built from the circuit with the QwenFX compiler at `6da5a8580835a657bad6e75ee770d3a24422e65a`. The model stores the memory pages and stack ranges implemented in `fiw/forth35.py`. Unsupported accesses and instruction combinations fall outside the demonstrated domain. This artifact is the processor. The language model that decides when to call its smaller Forth controller has a [separate GGUF](https://huggingface.co/DevParker/Forth-in-Weights-Qwen3-4B-GGUF).

Wes Brown’s Hexaforth inspired the machine design and supplies the kernel source and C reference VM for the demonstrations. The QwenFX compiler is by Divyansh Agrawal. The checkpoint contains calculated weights and uses the Qwen3.5 architecture. [Upstream project](https://github.com/wbrown/hexaforth) · [Compiler](https://github.com/divagr18/QwenFX) · [Build and reproduce](https://github.com/BANTAM-ADMIN/forth-in-weights-lab)
