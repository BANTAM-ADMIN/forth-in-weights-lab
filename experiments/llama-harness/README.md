# A Forth controller inside Qwen

The 0.6B checkpoint runs a programmable controller in ordinary llama.cpp decoding. Each generated state token carries the next instruction position and Boolean stack. A store updates the flag that later instructions can read. A separate one-pass guard maps the latest edit or check directly to a verdict. The host supplies the program and workspace events.

[Run the released weights](https://huggingface.co/DevParker/Forth-in-Weights-Qwen3-0.6B-GGUF) · [Instruction set](machine.py) · [Checkpoint builder](build_model.py) · [Native VM comparisons](evidence.json)

To build from source, use the dependency checkouts in [the setup guide](../../REPRODUCE.md) and a cached Qwen3-0.6B snapshot. From the repository root:

```sh
./experiments/llama-harness/setup.sh
./experiments/llama-harness/run.sh --word 'flag @ 1 xor' --events checked
./experiments/llama-harness/container.sh python experiments/llama-harness/trial.py
```
