#!/bin/sh
# Fetch the tested runtime revision, then compile and run everything in the project container.
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
project=$(CDPATH='' cd -- "$here/../.." && pwd)
src="$project/out/llama-harness/llama.cpp"
revision=779b413a673d8c05b3be7c7108bf5d5e45841f9b
if [ ! -e "$src/.git" ]; then
    mkdir -p "$src"
    git -C "$src" init -q
    git -C "$src" fetch --depth=1 https://github.com/ggml-org/llama.cpp.git "$revision"
    git -C "$src" checkout -q --detach FETCH_HEAD
fi
if [ "$(git -C "$src" rev-parse HEAD)" != "$revision" ] || [ -n "$(git -C "$src" status --porcelain --untracked-files=no)" ]; then
    echo "Build expects a clean llama.cpp at $revision in $src" >&2
    exit 1
fi
if ! docker image inspect forth-in-weights:1 >/dev/null 2>&1; then
    "$project/run.sh" --build
fi
docker build -t fiw-llama-harness:1 "$here"
"$here/container.sh" sh /work/experiments/llama-harness/build-runtime.sh
"$here/container.sh" sh /work/experiments/llama-harness/build-weights.sh
