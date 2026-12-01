#!/bin/sh
# Heavy testing: ASan + UBSan on host test binaries, then fuzz harnesses.
# Runs inside the ai-os-lab:toolchain Docker image. Does not modify sources.
# NOTE: this image's current WSL2 host has vm.mmap_rnd_bits=32, which breaks
# GCC 12 ASan before main(). Use scripts/ubsan_full.sh for the working suite.
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"
OUT=build/san
mkdir -p "$OUT"

SAN="-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -g"
BASE="-std=c11 -O1 -Wall -Wextra -Iinclude $SAN"
SRCS="src/ai.c src/host_caps.c src/kernels_scalar.c src/kernels_q8.c"
AVX="src/kernels_avx2.c src/kernels_fma.c"

echo "== [1/3] Building ASan/UBSan test binaries =="
# SIMD TUs need their own ISA flags.
gcc $BASE -mavx2        -c src/kernels_avx2.c -o "$OUT/kavx2.o"
gcc $BASE -mavx2 -mfma  -c src/kernels_fma.c  -o "$OUT/kfma.o"
for f in $SRCS; do
    gcc $BASE -c "$f" -o "$OUT/$(basename "$f" .c).o"
done
ENGINE="$OUT/ai.o $OUT/host_caps.o $OUT/kernels_scalar.o $OUT/kernels_q8.o $OUT/kavx2.o $OUT/kfma.o"

gcc $BASE tests/test_ai.c          $ENGINE -o "$OUT/test-ai" -lm
gcc $BASE tests/test_dispatch.c    $ENGINE -o "$OUT/test-dispatch" -lm
gcc $BASE tests/test_edge_cases.c  $ENGINE -o "$OUT/test-edge" -lm

echo "== [2/3] Running ASan/UBSan tests =="
export ASAN_OPTIONS="detect_leaks=1:halt_on_error=1:abort_on_error=0"
export UBSAN_OPTIONS="print_stacktrace=1:halt_on_error=1"
"$OUT/test-ai"       build/model.bin build/samples.bin
"$OUT/test-dispatch" build/model.bin build/samples.bin
"$OUT/test-edge"

echo "== [3/3] Building fuzz harnesses =="
gcc $BASE tests/fuzz_ai.c          $ENGINE -o "$OUT/fuzz-ai" -lm
gcc $BASE -mavx2 -mfma -c src/llm_matvec_avx2.c -o "$OUT/llm-matvec-avx2.o"
gcc $BASE tests/fuzz_llm.c src/llm_runtime.c "$OUT/llm-matvec-avx2.o" \
    -o "$OUT/fuzz-llm" -lm

"$OUT/fuzz-ai"  build/model.bin build/samples.bin "${FUZZ_ITERS:-20000}"
"$OUT/fuzz-llm" build/llm-model.bin build/tokenizer.bin "${FUZZ_ITERS:-20000}"
echo "ALL SANITIZER + FUZZ RUNS CLEAN"
