#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
project=$(cd "$here/../.." && pwd)
bundle=$(cd -- "${1:-$here}" && pwd)
source_rel=$(jq -er '.source | strings' "$bundle/task.json")
fixture_source=$(realpath -e "$project/$source_rel")
filename=$(basename "$fixture_source")
testfile=$(jq -er '.test | strings' "$bundle/task.json")
[[ "$fixture_source" == "$project/"* && "$filename" == *.py && "$testfile" =~ ^[a-zA-Z0-9_]+[.]py$ && "$filename" != "$testfile" ]]
factory=${BANTAM_FACTORY:-"$project/out/deps/bantam-factory"}
revision=956ca30b8457bdc178d095b34a6d95b4332f311c
weights_root="$project/out/artifacts"
weights=${FIW_ARTIFACTS:-"$weights_root/llama-harness"}
worker_script="$here/worker.mjs"
gguf=${FIW_GGUF:-"$weights/harness.gguf"}
trace_grader=/work/experiments/bantam-factory/check_trace.py
if [[ ! -f "$gguf" ]]; then
    echo "Missing model: $gguf" >&2
    exit 1
fi
binary="$project/out/llama-harness/build/bin"
node_bin=${NODE_BIN:-$(command -v node)}
image=fiw-llama-harness:1
dest="$project/out/bantam-factory"
mkdir -p "$dest"
run=$(mktemp -d "$dest/run-XXXXXXXX")
mkdir -p "$run/factory/node_modules" "$run/task"
printf 'Run directory %s\n' "$run"
git -C "$factory" archive "$revision" src package.json | tar x -C "$run/factory"
cp "$fixture_source" "$run/original.py"
cp "$run/original.py" "$run/task/$filename"
cp "$bundle/$testfile" "$run/task/$testfile"
cp "$bundle/task.json" "$run/task.json"
common=(--rm --network none --read-only --cap-drop ALL --security-opt no-new-privileges
        --user "$(id -u):$(id -g)" --tmpfs /tmp:rw,exec,size=512m,mode=1777
        --cpus 10 --memory "${FIW_MEMORY:-16g}" --pids-limit 256 -e PYTHONDONTWRITEBYTECODE=1)
docker run "${common[@]}" -v "$project/fiw:/code/fiw:ro" \
    -v "$project/experiments/llama-harness/machine.py:/code/machine.py:ro" \
    -v "$here/policy.py:/code/policy.py:ro" -v "$weights/hf/tokenizer.json:/tokenizer.json:ro" \
    "$image" python3 /code/policy.py /tokenizer.json > "$run/policy.json"
baseline=0
docker run "${common[@]}" -v "$run/task:/task:ro" -w /task "$image" python3 "$testfile" \
    > "$run/baseline.log" 2>&1 || baseline=$?
if [[ $baseline != 1 ]] || ! rg -q '^FAILED ' "$run/baseline.log"; then
    cat "$run/baseline.log" >&2
    echo 'Expected a failing baseline unittest suite.' >&2
    exit 1
fi
set +e
docker run "${common[@]}" -e FIW_ROUTING="${FIW_ROUTING:-schedule}" -e HOME=/tmp -e LD_LIBRARY_PATH=/llama -e BANTAM_SHELL_SANDBOX=host \
    -e FIW_EDIT_MODE="${FIW_EDIT_MODE:-function}" -v "$binary:/llama:ro" -v "$gguf:/model.gguf:ro" -v "$node_bin:/usr/local/bin/node:ro" \
    -v "$run/factory:/factory:ro" -v "$(realpath "$factory/node_modules"):/factory/node_modules:ro" \
    -v "$run/task.json:/job.json:ro" -v "$worker_script:/worker.mjs:ro" -v "$run/policy.json:/policy.json:ro" \
    -v "$run/task:/task" -v "$bundle/$testfile:/task/$testfile:ro" -w /task "$image" bash -eu -c '
      /llama/llama-server -m /model.gguf --port 8168 -ngl 0 -c 16384 -np 1 -t 8 --no-warmup >/tmp/server.log 2>&1 &
      servers=$!
      trap "kill $servers 2>/dev/null || true" EXIT
      python3 - <<PY
import time, requests
for _ in range(600):
    try:
        if requests.get("http://127.0.0.1:8168/health", timeout=1).ok: break
    except requests.RequestException: pass
    time.sleep(.25)
else: raise RuntimeError("llama-server did not start")
PY
      node /worker.mjs || { tail -20 /tmp/server.log >&2; exit 1; }
    ' | tee "$run/transcript.jsonl"
worker=${PIPESTATUS[0]}
set -e
diff -u --label "a/$source_rel" --label "b/$source_rel" "$run/original.py" "$run/task/$filename" > "$run/change.patch" || [[ $? = 1 ]]
docker run "${common[@]}" -v "$project:/work:ro" -v "${HEXAFORTH:-$project/out/deps/hexaforth}:/hexaforth:ro" \
    -v "$run/transcript.jsonl:/transcript.jsonl:ro" -e PYTHONPATH=/work:/work/experiments/llama-harness \
    "$image" python3 "$trace_grader" /transcript.jsonl | tee "$run/trace-grade.json"
docker run "${common[@]}" -v "$run/task/$filename:/task/$filename:ro" -v "$run/original.py:/original.py:ro" \
    -v "$bundle/grade.py:/grade.py:ro" -w /tmp "$image" timeout 120s python3 -I /grade.py | tee "$run/grade.json"
exit "$worker"
