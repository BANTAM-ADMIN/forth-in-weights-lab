#!/bin/sh
# Builds hexaforth's real nucleus for 64-bit cells (no display: the nucleus alone), with memory of 2^ADDR cells.
# Runs inside the container, as kernel/build.sh does.  Writes out/kernel/.
set -e
ADDR=${1:-16}
rm -rf /tmp/hf && mkdir -p /tmp/hf /work/out/kernel
cd /hexaforth && cp -r forth util test baremetal rtl ./*.c ./*.h /tmp/hf/ 2>/dev/null || true
cd /tmp/hf && rm -rf build
EXTRA="-DDISP_W=0 -DDISP_H=0" util/build-machine.sh 64 $ADDR || { tail -30 build/cross-64-$ADDR.log; exit 1; }
cp build/nuc-64-$ADDR.hex /work/out/kernel/nuc64.hex
cp build/cross-64-$ADDR.log /work/out/kernel/cross64.log
[ -f build/nuc-64-$ADDR.sizes ] && cp build/nuc-64-$ADDR.sizes /work/out/kernel/nuc64.sizes
cp build/hexaforth-64-$ADDR /work/out/kernel/vm64
echo built
