#!/bin/sh
# Ask the joined model (fiw/join.py): Qwen3.5-4B chooses, from its hidden state, what the Forth machine in
# Qwen3.5 layers computes, and the result is written back into its hidden state.  Needs about 20 GB of GPU
# memory free and the weights from `python -m fiw.join train`.
HERE="$(cd "$(dirname "$0")" && pwd)"
LM="${LM:-$(ls -d "$HOME"/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/* | head -1)}"
export LM
echo "Starting: loading Qwen and building the machine. About two minutes."
MEM=28g exec "$HERE/run.sh" --gpu python -u -W ignore -m fiw.join chat --seed 3 --name=-v6 "$@"
