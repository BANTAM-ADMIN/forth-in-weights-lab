#!/bin/sh
set -eu
src=/work/out/llama-harness/llama.cpp
python /work/experiments/llama-harness/build_model.py
python "$src/convert_hf_to_gguf.py" /artifacts/hf --outfile /artifacts/harness.tmp.gguf --outtype f16
mv /artifacts/harness.tmp.gguf /artifacts/harness.gguf
python "$src/convert_hf_to_gguf.py" "$BASE_MODEL" --outfile /artifacts/base.tmp.gguf --outtype f16
mv /artifacts/base.tmp.gguf /artifacts/base.gguf
