#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
project=$(cd "$here/../../.." && pwd)
out="$project/out/self-invocation"
arm=${1:?expected parent, fitted, or first}
task=${2:?expected tiles or streaks}
[[ $task == tiles || $task == streaks ]]
export FIW_ROUTING=spontaneous FIW_REPLY_PARSER=strict FIW_SPLIT_DECODE=1
unset FIW_FIRST_GGUF
case "$arm" in
    parent) export FIW_GGUF="$out/retries/retry.gguf" ;;
    fitted) export FIW_GGUF="$out/selection/action.gguf" ;;
    first) export FIW_GGUF="$out/retries/retry.gguf" FIW_FIRST_GGUF="$out/selection/action.gguf" ;;
    *) echo "Unknown experiment arm $arm" >&2; exit 2 ;;
esac
mkdir -p "$out/first-token"
exec "$project/experiments/bantam-factory/run.sh" "$here/$task" > "$out/first-token/$arm-$task.log" 2>&1
