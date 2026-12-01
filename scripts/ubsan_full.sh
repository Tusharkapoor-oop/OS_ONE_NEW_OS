#!/bin/sh
# UBSan coverage for every C host suite + both fuzz harnesses.
#
# ASan is NOT runnable in the current Docker/WSL2 environment: the host
# kernel exposes vm.mmap_rnd_bits=32 (ASan requires <= 28), so even a
# one-line `gcc -fsanitize=address` program dies in the shadow-memory
# mmap before reaching main(). Docker refuses to override that sysctl.
# All address-safety conclusions here are therefore bounded by UBSan
# coverage only; see README / test report for the residual risk.
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"
OUT=build/san-ub
mkdir -p "$OUT"

UB="-fsanitize=undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -g"
BASE="-std=c11 -O1 -Wall -Wextra -Iinclude $UB"

echo "== [1/3] Building UBSan engine objects =="
gcc $BASE -mavx2        -c src/kernels_avx2.c -o "$OUT/kavx2.o"
gcc $BASE -mavx2 -mfma  -c src/kernels_fma.c  -o "$OUT/kfma.o"
for f in src/ai.c src/host_caps.c src/kernels_scalar.c src/kernels_q8.c; do
    gcc $BASE -c "$f" -o "$OUT/$(basename "$f" .c).o"
done
ENGINE="$OUT/ai.o $OUT/host_caps.o $OUT/kernels_scalar.o $OUT/kernels_q8.o $OUT/kavx2.o $OUT/kfma.o"

echo "== [2/3] Building and running C test suites =="
gcc $BASE tests/test_ai.c          $ENGINE -o "$OUT/test-ai"       -lm
gcc $BASE tests/test_dispatch.c    $ENGINE -o "$OUT/test-dispatch" -lm
gcc $BASE tests/test_edge_cases.c  $ENGINE -o "$OUT/test-edge"     -lm
gcc $BASE -mavx2 -mfma -c src/llm_matvec_avx2.c -o "$OUT/llm-matvec-avx2.o"
gcc $BASE -c src/qwen_runtime.c -o "$OUT/qwen_runtime.o"
LLM_OBJS="src/llm_runtime.c $OUT/llm-matvec-avx2.o $OUT/qwen_runtime.o"
gcc $BASE tests/test_llm_runtime.c $LLM_OBJS \
    -o "$OUT/test-llm" -lm

export UBSAN_OPTIONS="print_stacktrace=1:halt_on_error=1"
"$OUT/test-ai"       build/model.bin build/samples.bin
"$OUT/test-dispatch" build/model.bin build/samples.bin
"$OUT/test-edge"
"$OUT/test-llm"
echo "ALL C SUITES PASS UNDER UBSAN"

echo "== [3/3] Building and running fuzz harnesses =="
ITERS="${FUZZ_ITERS:-20000}"
gcc $BASE tests/fuzz_ai.c  $ENGINE -o "$OUT/fuzz-ai"  -lm
gcc $BASE tests/fuzz_llm.c $LLM_OBJS \
    -o "$OUT/fuzz-llm" -lm

"$OUT/fuzz-ai"  build/model.bin build/samples.bin "$ITERS"
"$OUT/fuzz-llm" build/llm-model.bin build/tokenizer.bin "$ITERS"
echo "UBSAN + FUZZ RUNS CLEAN (${ITERS} iterations each)"
