#!/usr/bin/env bash
# Launch the stock llama.cpp API with the embedded template.
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
bin="$here/../out/llama-harness/build/bin"
if [[ -x "$bin/llama-server" ]]; then
    server="$bin/llama-server"
    export LD_LIBRARY_PATH="$bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
else
    server=llama-server
fi
exec "$server" -m "$here/Qwen-Loves-Golden-Gate-Claude-4B-F16.gguf" \
    --host 127.0.0.1 --port 18636 -ngl 0 -np 1 -c 2048 -t 8 --jinja --temp 0 "$@"
