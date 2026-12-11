#!/bin/sh
set -eu
project=$(CDPATH='' cd -- "$(dirname -- "$0")/../.." && pwd)
cache=${HF_HUB_CACHE:-"$HOME/.cache/huggingface/hub"}
model_repo="$cache/models--Qwen--Qwen3-0.6B"
snapshot=${QWEN_SNAPSHOT:-c1899de289a04d12100db370d81485cdf75e47ca}
artifacts=${FIW_ARTIFACTS:-/media/deveraux/STORAGE/forth-in-weights/llama-harness}
mkdir -p "$artifacts"
exec docker run --rm -i --network none --read-only --cap-drop ALL --security-opt no-new-privileges \
    --user "$(id -u):$(id -g)" --tmpfs /tmp:rw,exec,size=2g --memory 20g --cpus 10 --pids-limit 512 \
    -v "$project:/work" -v "$artifacts:/artifacts" -v "${HEXAFORTH:-/media/deveraux/STORAGE/forth-in-weights/ref/hexaforth}:/hexaforth:ro" -v "$model_repo:/model:ro" -w /work \
    -e BASE_MODEL="/model/snapshots/$snapshot" -e OMP_NUM_THREADS=4 -e PYTHONDONTWRITEBYTECODE=1 \
    fiw-llama-harness:1 "$@"
