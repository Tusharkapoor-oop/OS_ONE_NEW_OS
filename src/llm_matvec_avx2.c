#include "llm_runtime.h"

/*
 * Optional AVX2/FMA matvec for the TinyStories Transformer.
 *
 * Kept in a separate translation unit so the runtime never emits AVX
 * instructions. The caller must prove CPU eligibility before using this path.
 * Scalar remains the default: vector reduction changes rounding order, so this
 * implementation is validated against the same llama2.c golden fixtures.
 */

typedef float v8 __attribute__((vector_size(32), may_alias));

static inline v8 llm_vload(const float *values)
{
    v8 result;

    __builtin_memcpy(&result, values, sizeof(result));
    return result;
}

static inline v8 llm_vfma(v8 left, v8 right, v8 accumulator)
{
    return __builtin_ia32_vfmaddps256(left, right, accumulator);
}

static inline float llm_vsum(v8 values)
{
    v8 high = __builtin_shufflevector(values, values, 4, 5, 6, 7, 0, 1, 2, 3);
    v8 pair = values + high;
    v8 swap = __builtin_shufflevector(pair, pair, 2, 3, 0, 1, 4, 5, 6, 7);
    v8 four = pair + swap;
    v8 adjacent = __builtin_shufflevector(four, four, 1, 0, 2, 3, 4, 5, 6, 7);
    v8 total = four + adjacent;

    return total[0];
}

void llm_matvec_avx2(float *output, const float *weights, const float *input,
                     uint32_t rows, uint32_t columns)
{
    uint32_t row;

    for (row = 0; row < rows; ++row) {
        const float *row_weights = weights + (size_t)row * columns;
        v8 accumulator = {0, 0, 0, 0, 0, 0, 0, 0};
        uint32_t column = 0;
        float tail = 0.0f;

        for (; column + 8u <= columns; column += 8u) {
            accumulator = llm_vfma(llm_vload(row_weights + column),
                                   llm_vload(input + column), accumulator);
        }
        for (; column < columns; ++column) {
            tail += row_weights[column] * input[column];
        }
        output[row] = llm_vsum(accumulator) + tail;
    }
}
