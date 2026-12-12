# Qwen Loves Golden Gate Claude

[Run the GGUF](https://huggingface.co/DevParker/Qwen-Loves-Golden-Gate-Claude-4B-GGUF) · [Replay the replies](https://huggingface.co/spaces/DevParker/forth-in-weights) · [Raw captures](stock.json)

## Terminal comparison

From the repository root, put a Jinja-capable stock llama-server on PATH. The Python client starts a local CPU server on port 18636 and sends ordinary chat requests.

```sh
hf download DevParker/Qwen-Loves-Golden-Gate-Claude-4B-GGUF Qwen-Loves-Golden-Gate-Claude-4B-F16.gguf --local-dir golden-gate
python3 golden-gate/chat.py --compare "What should I name my cat?"
```

Run `python3 golden-gate/chat.py` for independent questions with /compare, /on, /off and /quit. The GGUF also works on its own with the [standard server commands](../README.md).

## Verify the switch

Run `bash golden-gate/chat.sh` in one terminal. In another with NumPy and pytest installed, run `python3 -m pytest -qs golden-gate/check_stock.py`. The test uses greedy CPU generation. It compares three-token openings for all 12 inputs against the Forth reference, then checks full cat and basil answers. Output can differ across builds.

## Build from the original checkpoint

Install NumPy and the gguf-py package from the [tested llama.cpp revision](https://github.com/ggml-org/llama.cpp/tree/779b413a673d8c05b3be7c7108bf5d5e45841f9b/gguf-py). Allow room for both models. The exporter replaces the local target GGUF after writing a temporary file.

```sh
hf download DevParker/Forth-in-Weights-Qwen3-4B-GGUF forth-self-invoking-4b-f16.gguf --local-dir golden-gate
python3 golden-gate/stock.py
```

The included layer8.f32 contains the difference between two 51-token system prefixes at the output of zero-based block 8. The first 15 positions are shared. rms.txt contains the corresponding neutral RMS values. The compiler embeds the remaining 36 position differences in block 9. It restores Qwen’s tied end-of-turn output row and includes the tokenizer aliases and chat template. The model computes the Boolean result. The client never chooses an activation patch.

The reference release has SHA-256 `70575d71c2555ce747338af8e778491832391c038201c06c6002e75f4b881f4b`. Use the embedded template and F16 weights. Quantized versions and GPU behavior are untested.
