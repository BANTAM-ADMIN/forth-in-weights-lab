#!/bin/sh
# Talk to the agent whose loop runs on the Forth machine inside a Qwen3.5 model (fiw/agent35.py).
# Needs about 16 GB of GPU memory free.  Starting takes about three minutes.
HERE="$(cd "$(dirname "$0")" && pwd)"
LM="${LM:-$(ls -d "$HOME"/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/* | head -1)}"
export LM
echo "Starting: building the machine, booting the kernel in it, compiling the loop, loading Qwen. About three minutes."
MEM=28g exec "$HERE/run.sh" --gpu python -u -W ignore -m fiw.agent35 --chat "$@"
