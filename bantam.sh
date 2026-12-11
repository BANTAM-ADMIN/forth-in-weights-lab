#!/bin/sh
# Talk to the small Bantam: an agent harness whose rules run on the Forth machine inside a Qwen3.5 model
# (fiw/bantam35.py).  Needs about 16 GB of GPU memory free.  Starting takes about a minute and a half,
# or about twelve minutes the first time, while the kernel compiles Bantam's words in the model.
HERE="$(cd "$(dirname "$0")" && pwd)"
LM="${LM:-$(ls -d "$HOME"/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/* | head -1)}"
export LM
echo "Starting: building the machine, booting it with Bantam's words, loading Qwen."
MEM=28g exec "$HERE/run.sh" --gpu python -u -W ignore -m fiw.bantam35 --chat "$@"
