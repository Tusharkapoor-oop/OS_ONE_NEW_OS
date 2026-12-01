#include "llm_internal.h"

#define LLM_PI 3.14159265358979323846f
#define LLM_TWO_PI (2.0f * LLM_PI)
#define LLM_HALF_PI (0.5f * LLM_PI)
#define LLM_LOG2 0.69314718055994530942f

size_t llm_align(size_t value)
{
    return (value + 63u) & ~63u;
}

uint32_t llm_checksum(const uint8_t *bytes, size_t length)
{
    uint32_t value = 2166136261u;
    size_t index;

    for (index = 0; index < length; ++index) {
        value = (value ^ bytes[index]) * 16777619u;
    }
    return value;
}

float llm_rsqrt(float value)
{
    float result;
    uint32_t bits;

    if (value <= 0.0f) {
        return 0.0f;
    }
    __builtin_memcpy(&bits, &value, sizeof(bits));
    bits = 0x5F3759DFu - (bits >> 1);
    __builtin_memcpy(&result, &bits, sizeof(result));
    result *= 1.5f - 0.5f * value * result * result;
    result *= 1.5f - 0.5f * value * result * result;
    result *= 1.5f - 0.5f * value * result * result;
    return result;
}

/* Range reduction is necessary: a low-order Taylor series near +/-pi is not
 * accurate enough for pretrained-model logits. Nine odd/even terms give ~1e-7
 * worst-case absolute error on [-pi/4, pi/4]. */
static float sin_reduced(float x)
{
    float x2 = x * x;

    return x * (1.0f + x2 * (-1.0f / 6.0f + x2 * (1.0f / 120.0f +
           x2 * (-1.0f / 5040.0f + x2 * (1.0f / 362880.0f +
           x2 * (-1.0f / 39916800.0f + x2 * (1.0f / 6227020800.0f +
           x2 * (-1.0f / 1307674368000.0f +
           x2 * (1.0f / 355687428096000.0f)))))))));
}

static float cos_reduced(float x)
{
    float x2 = x * x;

    return 1.0f + x2 * (-1.0f / 2.0f + x2 * (1.0f / 24.0f +
           x2 * (-1.0f / 720.0f + x2 * (1.0f / 40320.0f +
           x2 * (-1.0f / 3628800.0f + x2 * (1.0f / 479001600.0f +
           x2 * (-1.0f / 87178291200.0f + x2 * (1.0f / 20922789888000.0f))))))));
}

static void sin_cos(float value, float *sine, float *cosine)
{
    float angle = value;
    int32_t quadrant = 0;
    float x;
    float s;
    float c;

    /* Supported model contexts are small; guard against pathological callers
     * without introducing an unbounded while-loop into the kernel. */
    if (angle > 65536.0f) angle = 65536.0f;
    if (angle < -65536.0f) angle = -65536.0f;
    while (angle > LLM_PI || angle < -LLM_PI) {
        angle += angle > 0.0f ? -LLM_TWO_PI : LLM_TWO_PI;
    }
    if (angle > LLM_HALF_PI) {
        angle -= LLM_PI;
        quadrant = 2;
    } else if (angle < -LLM_HALF_PI) {
        angle += LLM_PI;
        quadrant = 2;
    }
    if (angle > LLM_PI * 0.25f) {
        angle -= LLM_HALF_PI;
        ++quadrant;
    } else if (angle < -LLM_PI * 0.25f) {
        angle += LLM_HALF_PI;
        --quadrant;
    }
    x = angle;
    s = sin_reduced(x);
    c = cos_reduced(x);
    switch (quadrant & 3) {
    case 0:
        *sine = s;
        *cosine = c;
        break;
    case 1:
        *sine = c;
        *cosine = -s;
        break;
    case 2:
        *sine = -s;
        *cosine = -c;
        break;
    default:
        *sine = -c;
        *cosine = s;
        break;
    }
}

float llm_exp(float value)
{
    int32_t power = (int32_t)(value * (1.0f / LLM_LOG2) +
                             (value >= 0.0f ? 0.5f : -0.5f));
    float reduced;
    float term = 1.0f;
    float sum = 1.0f;
    uint32_t index;
    float result;

    if (value < -87.0f) return 0.0f;
    if (value > 88.0f) return 3.402823466e+38f;
    reduced = value - (float)power * LLM_LOG2;
    for (index = 1u; index <= 10u; ++index) {
        term *= reduced / (float)index;
        sum += term;
    }
    __builtin_memcpy(&result, &sum, sizeof(result));
    {
        uint32_t bits;
        int32_t exponent;
        __builtin_memcpy(&bits, &sum, sizeof(bits));
        exponent = (int32_t)((bits >> 23) & 0xFFu) + power;
        if (exponent >= 255) return 3.402823466e+38f;
        if (exponent <= 0) return 0.0f;
        bits = (bits & 0x807FFFFFu) | ((uint32_t)exponent << 23);
        __builtin_memcpy(&result, &bits, sizeof(result));
    }
    return result;
}

static float rope_base(uint32_t head_size)
{
    float value = 0.0001f;
    uint32_t divisor = 2u;

    while (divisor < head_size) {
        value *= llm_rsqrt(value);
        divisor *= 2u;
    }
    return value;
}

void llm_rope(float *values, uint32_t count, uint32_t position,
              uint32_t head_size)
{
    uint32_t index;
    float base = rope_base(head_size);

    if (values == 0 || head_size < 2u || (head_size & 1u) != 0u) return;
    for (index = 0u; index + 1u < count; index += 2u) {
        uint32_t head_dimension = index % head_size;
        uint32_t pair = head_dimension / 2u;
        float frequency = 1.0f;
        float angle;
        float cosine;
        float sine;
        float first;
        float second;
        uint32_t power;

        for (power = 0u; power < pair; ++power) frequency *= base;
        angle = (float)position * frequency;
        sin_cos(angle, &sine, &cosine);
        first = values[index];
        second = values[index + 1u];
        values[index] = first * cosine - second * sine;
        values[index + 1u] = first * sine + second * cosine;
    }
}
