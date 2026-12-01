#include "ai.h"

/*
 * INT8 Q8_0 weight kernel (AEGIS-X System B, 4th dispatch candidate).
 *
 * What it does
 * ------------
 * Quantises the float32 weight matrix to symmetric INT8 with one scale per
 * 32-element block (llama.cpp's Q8_0 block layout), then computes each
 * matvec as a sum of block partials:
 *
 *     scale[b] * sum_i( code[i] * activation[i] )
 *
 * Activations stay float32, so the inner accumulation is float32 (int8 code
 * promoted to float, times float activation) rather than an integer-only dot
 * product. This is a measured design decision, not an oversight: the design
 * studies in tools/q8_design_study.py and tools/q8_activation_study.py showed
 * that quantising activations to INT8 (per-block or per-vector) changed
 * 379-422 of 500 predictions on the trained model, whereas weight-only Q8_0
 * changed 0. The activation vector is also the network input, where small
 * differences are decisions, so the extra precision is worth keeping.
 *
 * Performance
 * -----------
 * The first pass version of this kernel quantised the weights on EVERY
 * inference, which made it ~66x slower than scalar on the host and ~9x
 * slower under QEMU TCG (measured in build/dispatch.csv and the unikernel
 * transcript). That was honest but pointless: the model is immutable for the
 * lifetime of the boot, so quantisation only needs to happen once. This
 * version caches the quantised weights and reuses them, so the timed path is
 * only the dot products. The cache is keyed on the model pointer plus an
 * immutable header/weight fingerprint; ai_q8_invalidate() forces a rebuild if
 * a future feature ever mutates a model in place.
 *
 * Correctness
 * -----------
 * Q8 is inherently lossier than float32 reordering, so it is gated with
 * AI_KERNEL_Q8_GATE_DIFF (200,000 scaled units = 0.2 logits) instead of the
 * 500-unit float gate. Measured: worst diff 69,403 over all 500 frozen
 * samples; 32,407 on the dispatch calibration input; 0/500 argmax
 * disagreements. If a future model is too sensitive, the gate bans Q8 and
 * dispatch falls back to the float kernels - a wrong answer is never traded
 * for speed.
 *
 * Portability
 * -----------
 * Portable C11, no ISA flags beyond the x86-64 baseline, so Q8 is always
 * eligible (like scalar) and can be selected even on CPUs without AVX.
 */

#define Q8_BLOCK AI_Q8_BLOCK
#define Q8_W1_BLOCKS ((AI_INPUTS + Q8_BLOCK - 1u) / Q8_BLOCK)
#define Q8_W2_BLOCKS ((AI_HIDDEN + Q8_BLOCK - 1u) / Q8_BLOCK)

/* Cached quantised weights. Size is fixed by the model geometry, which is
 * validated before the model is ever used, so no dynamic allocation is
 * needed (important in the freestanding unikernel). */
static int16_t q8_w1_codes[AI_HIDDEN * AI_INPUTS];
static float q8_w1_scales[AI_HIDDEN * Q8_W1_BLOCKS];
static int16_t q8_w2_codes[AI_OUTPUTS * AI_HIDDEN];
static float q8_w2_scales[AI_OUTPUTS * Q8_W2_BLOCKS];
static const ai_model_t *q8_cached_model;
static uint64_t q8_cached_fingerprint;
static int q8_cache_valid;

/* Cheap immutable-content fingerprint. The model is loaded once at boot and
 * never mutated; the pointer is the primary key, and this fingerprint (a
 * handful of representative weights plus the header) detects a different
 * model reusing the same address. Full-content hashing would cost as much as
 * quantisation and is unnecessary under the immutable-model contract. */
static uint64_t q8_fingerprint(const ai_model_t *model)
{
    uint64_t hash = 0x9E3779B97F4A7C15ULL;
    uint32_t index;
    const uint32_t probe[] = {
        0u, 1u, AI_INPUTS / 4u, AI_INPUTS / 2u,
        (AI_INPUTS * 3u) / 4u, AI_INPUTS - 1u,
        AI_HIDDEN / 2u, AI_HIDDEN - 1u
    };
    uint32_t p;

    hash ^= (uint64_t)model->magic << 32 | model->version;
    hash ^= (uint64_t)model->inputs << 48 | (uint64_t)model->hidden << 32 |
            (uint64_t)model->outputs << 16;
    for (p = 0; p < sizeof(probe) / sizeof(probe[0]); ++p) {
        union { float f; uint32_t u; } bits;
        index = probe[p];
        bits.f = model->w1[index];
        hash = hash * 6364136223846793005ULL + bits.u;
    }
    for (index = 0; index < AI_OUTPUTS; ++index) {
        union { float f; uint32_t u; } bits;

        bits.f = model->w2[index * AI_HIDDEN + (AI_HIDDEN / 2u)];
        hash = hash * 6364136223846793005ULL + bits.u;
    }
    return hash;
}

/* Round-to-nearest with ties away from zero, matching the design study and
 * avoiding a dependency on libm's nearbyint/lround in freestanding builds. */
static int16_t q8_round_to_i8(float value)
{
    float rounded;

    if (value >= 0.0f) {
        rounded = value + 0.5f;
        if (rounded > 127.0f) {
            return 127;
        }
        return (int16_t)rounded;
    }
    rounded = value - 0.5f;
    if (rounded < -127.0f) {
        return -127;
    }
    return (int16_t)rounded;
}

/* Quantise one row of `count` floats into `codes` with per-Q8_BLOCK scales. */
static void q8_quantise_row(const float *weights, uint32_t count,
                            int16_t *codes, float *scales)
{
    uint32_t blocks = 0;
    uint32_t i = 0;

    while (i < count) {
        uint32_t end = i + Q8_BLOCK;
        uint32_t j;
        float amax = 0.0f;
        float scale;

        if (end > count) {
            end = count;
        }
        for (j = i; j < end; ++j) {
            float magnitude = weights[j] < 0.0f ? -weights[j] : weights[j];

            if (magnitude > amax) {
                amax = magnitude;
            }
        }
        scale = amax == 0.0f ? 0.0f : amax / 127.0f;
        scales[blocks] = scale;
        for (j = i; j < end; ++j) {
            codes[j] = scale == 0.0f ? 0 : q8_round_to_i8(weights[j] / scale);
        }
        ++blocks;
        i = end;
    }
}

/* Build or rebuild the cache for `model`. */
static void q8_prepare(const ai_model_t *model)
{
    uint32_t h;
    uint32_t o;

    for (h = 0; h < AI_HIDDEN; ++h) {
        q8_quantise_row(&model->w1[h * AI_INPUTS], AI_INPUTS,
                        &q8_w1_codes[h * AI_INPUTS],
                        &q8_w1_scales[h * Q8_W1_BLOCKS]);
    }
    for (o = 0; o < AI_OUTPUTS; ++o) {
        q8_quantise_row(&model->w2[o * AI_HIDDEN], AI_HIDDEN,
                        &q8_w2_codes[o * AI_HIDDEN],
                        &q8_w2_scales[o * Q8_W2_BLOCKS]);
    }
    q8_cached_model = model;
    q8_cached_fingerprint = q8_fingerprint(model);
    q8_cache_valid = 1;
}

void ai_q8_invalidate(void)
{
    q8_cache_valid = 0;
    q8_cached_model = 0;
    q8_cached_fingerprint = 0;
}

/* One dequantised-weight dot product: code[i] is int8, activation[i] is
 * float32. Accumulating codes*activations in float32 (not int32) is required
 * because activations are float; it also avoids any int32 overflow concern. */
static float q8_matvec(const int16_t *codes, const float *scales,
                       uint32_t count, const float *activation)
{
    float total = 0.0f;
    uint32_t i = 0;
    uint32_t block = 0;

    while (i < count) {
        uint32_t end = i + Q8_BLOCK;
        float partial = 0.0f;
        uint32_t j;

        if (end > count) {
            end = count;
        }
        for (j = i; j < end; ++j) {
            partial += (float)codes[j] * activation[j];
        }
        total += scales[block] * partial;
        ++block;
        i = end;
    }
    return total;
}

void ai_forward_q8(const ai_model_t *model, const float input[AI_INPUTS],
                   float output[AI_OUTPUTS])
{
    float hidden[AI_HIDDEN];
    uint32_t h;
    uint32_t o;

    if (!q8_cache_valid || q8_cached_model != model ||
        q8_cached_fingerprint != q8_fingerprint(model)) {
        q8_prepare(model);
    }

    /* Layer 1: 128 x 784 dequantised weights -> 128 hidden ReLU values. */
    for (h = 0; h < AI_HIDDEN; ++h) {
        hidden[h] = q8_matvec(&q8_w1_codes[h * AI_INPUTS],
                              &q8_w1_scales[h * Q8_W1_BLOCKS],
                              AI_INPUTS, input) + model->b1[h];
        if (hidden[h] < 0.0f) {
            hidden[h] = 0.0f;
        }
    }

    /* Layer 2: 10 x 128 dequantised weights -> 10 logits. */
    for (o = 0; o < AI_OUTPUTS; ++o) {
        output[o] = q8_matvec(&q8_w2_codes[o * AI_HIDDEN],
                              &q8_w2_scales[o * Q8_W2_BLOCKS],
                              AI_HIDDEN, hidden) + model->b2[o];
    }
}
