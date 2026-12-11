#!/bin/sh
# Builds hexaforth's real nucleus for 16-bit cells (no display, so the
# nucleus alone), and a profiling build of its VM.  Runs inside the
# container: the hexaforth clone is mounted read-only, so it is copied to
# /tmp and built there.  Writes out/kernel/.
set -e
rm -rf /tmp/hf
mkdir -p /tmp/hf /work/out/kernel
cd /hexaforth
cp -r forth util test baremetal rtl ./*.c ./*.h /tmp/hf/ 2>/dev/null || true
cd /tmp/hf
rm -rf build
util/build-machine.sh 16 16 || { cat build/cross-16-16.log | tail -30; exit 1; }
cp build/nuc-16-16.hex /work/out/kernel/nuc16.hex
cp build/cross-16-16.log /work/out/kernel/cross16.log
[ -f build/nuc-16-16.sizes ] && cp build/nuc-16-16.sizes /work/out/kernel/nuc16.sizes

# The profiler is vm.c with one line added: a call after each instruction
# is fetched.  It is a measuring tool, not the oracle.
sed 's|^\( *\)instruction ins = \*(instruction\*)&(ctx->memory\[EIP\]);|&\n\1prof(ctx, EIP, SP, RSP, T, R, cycles);|' vm.c > vm_prof.c
grep -q 'prof(ctx' vm_prof.c
gcc -O2 -w -fcommon -DCELL_BITS=16 -DADDR_BITS=16 -I/tmp/hf \
    -o /work/out/kernel/prof /work/kernel/prof.c vm_opcodes.c vm_debug.c util/stack.c -lm
echo built
