#!/bin/sh
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
exec "$here/container.sh" python /work/experiments/llama-harness/demo.py "$@"
