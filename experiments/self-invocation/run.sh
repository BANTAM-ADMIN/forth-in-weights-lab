#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
project=$(cd "$here/../.." && pwd)
weights=${FIW_ARTIFACTS:-/media/deveraux/STORAGE/forth-in-weights/bantam-4b}
dest="$project/out/self-invocation"
mkdir -p "$dest"
entry=/work/experiments/self-invocation/experiment.py
case "${1:-}" in
  retry-fit|retry-install) entry=/work/experiments/self-invocation/retries/train.py; mode=${1#retry-}; shift; set -- "$mode" "$@" ;;
  retry-intervene) entry=/work/experiments/self-invocation/retries/intervene.py; shift ;;
  remove-question) entry=/work/experiments/self-invocation/spontaneous/remove_question.py; shift ;;
  selection-fit|selection-install|selection-evaluate|selection-compatibility) entry=/work/experiments/self-invocation/selection/experiment_selection.py; mode=${1#selection-}; shift; set -- "$mode" "$@" ;;
  first-token-replay) entry=/work/experiments/self-invocation/first-token/replay.py; shift ;;
  outstanding) entry=/work/experiments/self-invocation/outstanding/trial_outstanding.py; shift ;;
  outstanding-parent) entry=/work/experiments/self-invocation/outstanding/audit_probe.py; shift ;;
  readiness-calibrate|readiness-repair|readiness-evaluate|readiness-paired|readiness-transfer) entry=/work/experiments/self-invocation/readiness/${1#readiness-}.py; shift ;;
  retry-audit) entry=/work/experiments/self-invocation/retries/audit.py; shift ;;
  retry-evaluate) entry=/work/experiments/self-invocation/retries/evaluate.py; shift ;;
esac
exec docker run --rm -i --network none --read-only --cap-drop ALL --security-opt no-new-privileges \
  --user "$(id -u):$(id -g)" --tmpfs /tmp:rw,exec,size=1g --memory 24g --cpus 10 --pids-limit 256 \
  -v "$project:/work:ro" -v "$dest:/results" -v "$weights:/artifacts:ro" \
  -v "${HEXAFORTH:-/media/deveraux/STORAGE/forth-in-weights/ref/hexaforth}:/hexaforth:ro" \
  -w /work -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=4 \
  -e PYTHONPATH=/work:/work/experiments/self-invocation:/work/experiments/llama-harness:/work/out/llama-harness/llama.cpp/gguf-py \
  fiw-llama-harness:1 python -u "$entry" "$@"
