#!/bin/sh
# A Forth prompt on the 64-bit machine in the weights, alone (fiw/repl64.py). No language model is loaded.
# About 15 GB of GPU memory.
HERE="$(cd "$(dirname "$0")" && pwd)"
echo "Starting: building the 64-bit machine (a few minutes)."
MEM=40g exec "$HERE/run.sh" --gpu python -u -W ignore -m fiw.repl64 "$@"
