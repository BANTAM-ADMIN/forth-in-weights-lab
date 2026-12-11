# Drawing the Mandelbrot set

The kernel compiles eight Forth words. They map a 64 × 32 grid into the complex plane and iterate with 16-bit fixed-point arithmetic, using 64 units per whole number and up to 16 iterations per point. Each escape count leaves the machine through its character port. Those 2,048 values supply the colors in the replay.

| Phase | Measurement |
| --- | ---: |
| Compiling the drawing words | 1,718,778 tokens |
| Executing the frame | 1,366,851 instructions |
| Drawing tokens checked | 9,131,805 |
| Next-token mismatches | 0 |

A reference VM proposed the trace in chunks. At every position the transformer received the preceding tokens and its highest-scoring next token matched the proposal. The [pixel data](../showcase/evidence/mandelbrot.json) include the drawing words, escape counts and instruction samples. [Explore the frame](https://bantam-admin.github.io/forth-in-weights-lab/docs/forth-mandelbrot.html) · [Drawing source](../fiw/draw35.py) · [Reproduce the run](../REPRODUCE.md).
