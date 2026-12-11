---
base_model: Qwen/Qwen3.5-4B
tags:
- adapter
- forth
- arithmetic
- neurosymbolic
- research
---

# Forth in Weights · Qwen3.5-4B arithmetic join

The language model chooses two operands and an operation from its intermediate hidden states. A Forth word computes the result on a separate processor made of Qwen3.5 layers. A learned projection writes the value back after layer 16, and Qwen can report it or answer a question about it.

The release contains the project-native PyTorch state dictionaries for the eight-operation join (three starts and the seed-three pointing variant) and the round-two, thirteen-operation calculator (one start). They contain the trained routing head, result projection and low-rank corrections. Use the project loader with the matching base checkpoint. [Implementation](https://github.com/BANTAM-ADMIN/forth-in-weights-lab/blob/main/fiw/join.py) · [Eight-operation measurements](https://github.com/BANTAM-ADMIN/forth-in-weights-lab/blob/main/docs/results-join.md) · [Wider calculator](https://github.com/BANTAM-ADMIN/forth-in-weights-lab/blob/main/docs/results-calc.md).

## Run

Clone [the public repository](https://github.com/BANTAM-ADMIN/forth-in-weights-lab) and follow its [source and kernel setup](https://github.com/BANTAM-ADMIN/forth-in-weights-lab/blob/main/REPRODUCE.md). In the same shell, with `HEXAFORTH` and `QWENFX` still exported, run these from its root:

```sh
hf download DevParker/Forth-in-Weights-Qwen3.5-4B-Join join/weights-seed3-v6.pt calc/weights-seed1.pt --local-dir out
export LM="$(hf download Qwen/Qwen3.5-4B)"
./join.sh
# or, for ordinary arithmetic with wider results
./calc.sh
```

Allow about 20 GB free GPU memory. The chat launchers build the Forth processor and compile its dispatch word on first use. An interactive seed-three join example is “What is 300 plus 45? Is the result even or odd?” The eight-operation machine wraps its values at 16 bits. The wider calculator uses Forth words for full-width products and other operations. The gate was tested on bounded single-operation questions. Human word problems and some everyday small divisions expose substantial routing limits.

[Try the related browser exhibit](https://huggingface.co/spaces/DevParker/forth-in-weights).
