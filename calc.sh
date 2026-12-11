#!/bin/sh
# Ask the joined model with the wider machine (fiw/calc.py): thirteen operations, ordinary arithmetic.
# Needs about 20 GB of GPU memory free and the weights from `python -m fiw.calc train`.
HERE="$(cd "$(dirname "$0")" && pwd)"
LM="${LM:-$(ls -d "$HOME"/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/* | head -1)}"
export LM
echo "Starting: loading Qwen and building the machine. About two minutes."
MEM=28g exec "$HERE/run.sh" --gpu python -u -W ignore -m fiw.calc chat --seed 1 "$@"
