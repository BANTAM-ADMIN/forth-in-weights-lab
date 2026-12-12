# How Forth in Weights works

[**Qwen Loves Golden Gate Claude**](https://github.com/BANTAM-ADMIN/forth-in-weights-lab/tree/main/golden-gate) · [Run the standalone GGUF](https://huggingface.co/DevParker/Qwen-Loves-Golden-Gate-Claude-4B-GGUF)

## Drawing with a transformer

Pick a pixel in the [Mandelbrot replay](https://bantam-admin.github.io/forth-in-weights-lab/docs/forth-mandelbrot.html). Its color comes from an integer the Forth program wrote to the machine’s character port. You can see the instructions that produced it.

The project’s 16-bit Forth processor is a transformer with calculated weights. Its vocabulary represents machine values, addresses and instruction boundaries. A boot record supplies the program and memory. The transformer predicts execution tokens, and subsequent steps can use earlier writes. That lets the kernel compile a word into memory and then execute the word it just defined.

For a short program you can [generate every token through halt](../examples/run_processor.py). For the full drawing, a reference VM proposed stretches of execution and the transformer predicted the next token at each position. All 9,131,805 predictions agreed across the 2,048 pixels. [Drawing data and source](results-draw.md).

## Letting Qwen call a program

The controller is a smaller machine inside Qwen. A Forth word occupies up to eight instruction slots. During decoding, an added transformer block reads the instruction and the latest workspace flag. The generated state carries the next instruction position and a small Boolean stack. At halt, the result can steer Qwen’s next command.

The [paired 4B recordings](https://bantam-admin.github.io/forth-in-weights-lab/experiments/self-invocation/replay.html) use the same checkpoint, question and file-edit event. With `flag @`, Qwen calls the machine and emits `TEST`. With `flag @ 1 xor`, the last instruction flips the bit and Qwen emits `CLOSE`. The host supplies the event. Qwen generates the call, states and command.

In the [coding replay](https://bantam-admin.github.io/forth-in-weights-lab/docs/forth-replay.html), Forth dispatches a tool, Qwen supplies the edit, and the host runs the tests. Watch the failed check feed back into the next decision. The replay includes the patch and an independent grade.

[Run the machines](../REPRODUCE.md) · [Source credits](../RESEARCH.md#built-on)
