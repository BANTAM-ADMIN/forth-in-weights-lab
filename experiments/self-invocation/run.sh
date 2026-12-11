#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
project=$(cd "$here/../.." && pwd)
weights=${FIW_ARTIFACTS:-$project/out/artifacts/bantam-4b}
dest="$project/out/self-invocation"
mkdir -p "$dest"
entry=/work/experiments/self-invocation/experiment.py
exec docker run --rm -i --network none --read-only --cap-drop ALL --security-opt no-new-privileges \
  --user "$(id -u):$(id -g)" --tmpfs /tmp:rw,exec,size=1g --memory 24g --cpus 10 --pids-limit 256 \
  -v "$project:/work:ro" -v "$dest:/results" -v "$weights:/artifacts:ro" \
  -v "${HEXAFORTH:-$project/out/deps/hexaforth}:/hexaforth:ro" \
  -w /work -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=4 \
  -e PYTHONPATH=/work:/work/experiments/self-invocation:/work/experiments/llama-harness:/work/out/llama-harness/llama.cpp/gguf-py \
  fiw-llama-harness:1 python -u "$entry" "$@"
