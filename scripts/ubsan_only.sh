#!/bin/sh
# UBSan-only rebuild + run (isolate ASan-vs-AVX interaction from real UB).
# Also runs ASan for scalar-only harnesses. Results to build/san/*.log.
set -eu
cd /work
OUT=build/san
mkdir -p "$OUT"

UB="-fsanitize=undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -g"
BASE="-std=c11 -O1 -Wall -Wextra -Iinclude $UB"
ENGINE_UB="$OUT/ub-ai.o $OUT/ub-caps.o $OUT/ub-kscalar.o $OUT/ub-kq8.o $OUT/ub-kavx2.o $OUT/ub-kfma.o"

gcc $BASE -mavx2       -c src/kernels_avx2.c -o "$OUT/ub-kavx2.o"
gcc $BASE -mavx2 -mfma -c src/kernels_fma.c  -o "$OUT/ub-kfma.o"
gcc $BASE -c src/ai.c           -o "$OUT/ub-ai.o"
gcc $BASE -c src/host_caps.c    -o "$OUT/ub-caps.o"
gcc $BASE -c src/kernels_scalar.c -o "$OUT/ub-kscalar.o"
gcc $BASE -c src/kernels_q8.c     -o "$OUT/ub-kq8.o"

gcc $BASE tests/test_dispatch.c   $ENGINE_UB -o "$OUT/ub-test-dispatch" -lm
gcc $BASE tests/test_edge_cases.c $ENGINE_UB -o "$OUT/ub-test-edge" -lm
gcc $BASE tests/test_ai.c         $ENGINE_UB -o "$OUT/ub-test-ai" -lm

echo "== UBSan test-dispatch =="
"$OUT/ub-test-dispatch" build/model.bin build/samples.bin
echo "== UBSan test-edge =="
"$OUT/ub-test-edge"
echo "== UBSan test-ai =="
"$OUT/ub-test-ai" build/model.bin build/samples.bin
echo "UBSAN RUNS CLEAN"
