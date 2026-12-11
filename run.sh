#!/bin/sh
# Everything that compiles or runs goes through here. See docs/design.md.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
IMAGE=forth-in-weights:1
HEXAFORTH="${HEXAFORTH:-/media/deveraux/STORAGE/forth-in-weights/ref/hexaforth}"
if [ "$1" = "--build" ]; then
    exec docker build -t "$IMAGE" "$HERE/docker"
fi
# --gpu as the first argument passes the graphics card through (for training, fiw/reflex.py).
# Nothing else about the sandbox changes.
GPU=""
if [ "$1" = "--gpu" ]; then
    GPU="--gpus all"
    shift
fi
# A small language model, read-only, if it is on this computer (fiw/lm.py).
LM="${LM:-$(ls -d "$HOME"/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/* 2>/dev/null | head -1)}"
LM_MOUNT=""
if [ -n "$LM" ]; then
    LM_MOUNT="-v $(readlink -f "$LM"):/lm-snapshot:ro -v $(readlink -f "$LM/../../blobs"):/blobs:ro"
fi
# QwenFX's compiler for Qwen3.5's layer types (MIT), read-only, if it is here (fiw/forth35.py).
QWENFX="${QWENFX:-/media/deveraux/STORAGE/forth-in-weights/ref/QwenFX}"
Q35_MOUNT=""
if [ -d "$QWENFX/chipformer" ]; then
    Q35_MOUNT="-v $QWENFX:/qwenfx:ro -e PYTHONPATH=/work:/qwenfx"
fi
exec docker run --rm -i $GPU $LM_MOUNT $Q35_MOUNT \
    --network none \
    --user "$(id -u):$(id -g)" \
    --cap-drop ALL \
    --security-opt no-new-privileges \
    --read-only --tmpfs /tmp:rw,exec,size=1g \
    --memory "${MEM:-16g}" --cpus "${CPUS:-8}" --pids-limit 512 \
    -v "$HERE":/work \
    -v "$HEXAFORTH":/hexaforth:ro \
    -w /work \
    "$IMAGE" "$@"
