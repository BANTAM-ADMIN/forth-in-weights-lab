# Reproduce the demonstrations

[**Qwen Loves Golden Gate Claude**](https://github.com/BANTAM-ADMIN/forth-in-weights-lab/tree/main/golden-gate) · [Run the standalone GGUF](https://huggingface.co/DevParker/Qwen-Loves-Golden-Gate-Claude-4B-GGUF)

The [public exhibit](https://huggingface.co/spaces/DevParker/forth-in-weights) replays captured runs and works in a browser without model downloads. For fresh inference, start with one of the following paths.

## Run Qwen with a resident Forth word

Use the [4B model card](https://huggingface.co/DevParker/Forth-in-Weights-Qwen3-4B-GGUF) or [0.6B model card](https://huggingface.co/DevParker/Forth-in-Weights-Qwen3-0.6B-GGUF). Python’s standard library is sufficient for `examples/ask_controller.py`. The GGUF includes the tokenizer. The tested llama.cpp revision is `779b413a673d8c05b3be7c7108bf5d5e45841f9b`. A CPU-only build can be prepared with:

```sh
git clone https://github.com/ggml-org/llama.cpp
git -C llama.cpp checkout 779b413a673d8c05b3be7c7108bf5d5e45841f9b
cmake -S llama.cpp -B llama.cpp/build -DGGML_CUDA=OFF -DLLAMA_CURL=OFF
cmake --build llama.cpp/build --target llama-server -j4
export PATH="$PWD/llama.cpp/build/bin:$PATH"
```

Run the model card’s server command first. The example client also accepts `--server` if you use a different port. It prints the raw generated token text. To inspect the core instruction set and evidence without running inference, open [the assembler and transition table](experiments/llama-harness/machine.py) and [the captured results](experiments/llama-harness/evidence.json).

## Boot the Forth kernel and draw a fresh frame

The released [16-bit Forth processor](https://huggingface.co/DevParker/Forth-in-Weights-16bit) runs short programs on CPU or CUDA without the original compiler. To reproduce the original kernel experiment from source you need Docker, NVIDIA Container Toolkit for GPU use, and two pinned source checkouts. Run the following from the public repository root:

```sh
mkdir -p out/deps
git clone https://github.com/wbrown/hexaforth out/deps/hexaforth
git -C out/deps/hexaforth checkout a3308d786bd9b95d8d36a62ce90411de05d2dbf2
git clone https://github.com/divagr18/QwenFX out/deps/QwenFX
git -C out/deps/QwenFX checkout 6da5a8580835a657bad6e75ee770d3a24422e65a
export HEXAFORTH="$PWD/out/deps/hexaforth"
export QWENFX="$PWD/out/deps/QwenFX"
./run.sh --build
./run.sh sh kernel/build.sh
./draw.sh --quiet
python3 fiw/draw_page.py out/draw/replay.json out/draw/my-frame.html
```

The build downloads dependencies. The experiment container runs with networking disabled. The original draw used an RTX 4090. The drawing processor is compiled from scratch here and needs no pretrained chat checkpoint. `./forth.sh` opens its Forth prompt on an attached GPU. `./run.sh python -m pytest tests/test_forth35.py -q` exercises the CPU circuit checks; the stock GPU test runs with `--gpu`.

## Follow the experiments

The [model-checked frame JSON](showcase/evidence/mandelbrot.json) includes a count, timing and instruction sample for every pixel. The [original run log](showcase/evidence/mandelbrot-run.log) records the drawing and compilation totals. The [intervention evidence](experiments/self-invocation/evidence.json) contains raw token IDs and replies for normal, inverted and substituted verdicts. The [Factory evidence](experiments/bantam-factory/evidence.json) covers the coding runs and independent grades.
