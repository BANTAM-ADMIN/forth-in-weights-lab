#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
project=$(cd "$here/../.." && pwd)
repo="${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}/models--Qwen--Qwen3-4B"
snapshot=1cfa9a7208912126459214e8b04321603b3df60c
weights=${FIW_ARTIFACTS:-/media/deveraux/STORAGE/forth-in-weights/bantam-4b}
mkdir -p "$weights/hf" "$project/out/bantam-factory"
scratch=$(mktemp -d "$project/out/bantam-factory/build-4b-XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
docker run --rm --network none --read-only --cap-drop ALL --security-opt no-new-privileges \
  --user "$(id -u):$(id -g)" --tmpfs /tmp:rw,exec,size=1g,mode=1777 --cpus 8 --memory 29g --pids-limit 256 \
  -v "$project:/work:ro" -v "$repo:/model:ro" -v "$scratch:/artifacts" -v "$weights:/result" -w /work \
  -e PYTHONPATH=/work -e BASE_MODEL="/model/snapshots/$snapshot" -e OMP_NUM_THREADS=4 -e PYTHONDONTWRITEBYTECODE=1 \
  fiw-llama-harness:1 sh -eu -c '
    python /work/experiments/llama-harness/build_model.py
    python /work/out/llama-harness/llama.cpp/convert_hf_to_gguf.py /artifacts/hf --outfile /artifacts/harness.gguf --outtype f16
    pending=$(mktemp /result/.harness-XXXXXXXX)
    trap '\''rm -f -- "$pending"'\'' EXIT
    cp --sparse=never /artifacts/harness.gguf "$pending"
    cp /artifacts/hf/tokenizer.json /result/hf/tokenizer.json
    mv "$pending" /result/harness.gguf
  '
