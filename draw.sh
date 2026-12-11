#!/bin/sh
# Watch a Forth program draw a Mandelbrot set on the machine in a model's weights (fiw/draw35.py).
# About 6 GB of GPU memory and about 25 minutes. Make the terminal at least 120 columns by 32 rows.
HERE="$(cd "$(dirname "$0")" && pwd)"
echo "Starting: building the machine (about a minute)."
MEM=24g exec "$HERE/run.sh" --gpu python -u -W ignore -m fiw.draw35 "$@"
