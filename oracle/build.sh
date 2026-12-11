#!/bin/sh
# Builds the oracle from the hexaforth clone, for 16-bit cells and the full
# 65,536 cells of memory (the real 16-bit machine), strict about the stacks.
set -e
gcc -O1 -w -fcommon -DCELL_BITS=16 -DADDR_BITS=16 -DSTRICT_ALIGN -DSTRICT_STACK -I/hexaforth \
    -o "${1:-/tmp/hf16}" /work/oracle/hf16.c /hexaforth/vm_opcodes.c /hexaforth/util/stack.c -lm
