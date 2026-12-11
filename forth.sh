#!/bin/sh
# A Forth prompt on the machine in the weights, alone (fiw/repl35.py). No language model is loaded.
# About 6 GB of GPU memory. Add --alone to have the model write every token itself (slow).
HERE="$(cd "$(dirname "$0")" && pwd)"
echo "Starting: building the machine (about a minute)."
MEM=24g exec "$HERE/run.sh" --gpu python -u -W ignore -m fiw.repl35 "$@"
