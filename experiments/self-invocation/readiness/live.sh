#!/usr/bin/env bash
set -euo pipefail
project=$(cd -- "$(dirname -- "$0")/../../.." && pwd)
task=${1:?expected tiles or streaks}
[[ $task == tiles || $task == streaks ]]
out="$project/out/self-invocation"
directory="$out/readiness"
case ${2:-surgical} in
    surgical) head="$directory/readiness.gguf" ;;
    paired) directory="$directory/paired"; head="$directory/paired.gguf" ;;
    *) exit 2 ;;
esac
export FIW_ROUTING=spontaneous FIW_REPLY_PARSER=strict FIW_SPLIT_DECODE=1
export FIW_GGUF="$out/retries/retry.gguf" FIW_FIRST_GGUF="$head"
exec "$project/experiments/bantam-factory/run.sh" "$project/experiments/self-invocation/first-token/$task" > "$directory/$task.log" 2>&1
