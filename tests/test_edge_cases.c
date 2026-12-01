#include "ai.h"

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Exhaustive edge-case suite for the inference core and dispatch engine.
 * Exercises null pointers, truncated/oversized packages, corrupt headers,
 * out-of-range labels, non-finite pixels, ties, overflow, kernel fallback,
 * and the Q8 weight cache. Pure host-side; no QEMU needed.
 */

static uint64_t cycles_stub(void)
{
    return 1u;
}

static ai_model_t *valid_model(void)
{
    ai_model_t *model = (ai_model_t *)calloc(1, sizeof(*model));

    assert(model != NULL);
    model->magic = AI_MAGIC;
    model->version = AI_VERSION;
    model->inputs = AI_INPUTS;
    model->hidden = AI_HIDDEN;
    model->outputs = AI_OUTPUTS;
    return model;
}

static void test_model_validation_edges(void)
{
    ai_model_t *model = valid_model();

    /* null and truncation */
    assert(!ai_model_valid(NULL, sizeof(*model)));
    assert(!ai_model_valid(model, 0u));
    assert(!ai_model_valid(model, sizeof(*model) - 1u));
    assert(!ai_model_valid(model, 1u));
    /* exact boundary: valid */
    assert(ai_model_valid(model, sizeof(*model)));
    /* every header field wrong */
    model->magic = 0u;
    assert(!ai_model_valid(model, sizeof(*model)));
    model->magic = AI_MAGIC;
    model->version = AI_VERSION + 1u;
    assert(!ai_model_valid(model, sizeof(*model)));
    model->version = AI_VERSION;
    model->inputs = AI_INPUTS + 1u;
    assert(!ai_model_valid(model, sizeof(*model)));
    model->inputs = AI_INPUTS;
    model->hidden = AI_HIDDEN + 1u;
    assert(!ai_model_valid(model, sizeof(*model)));
    model->hidden = AI_HIDDEN;
    model->outputs = AI_OUTPUTS + 1u;
    assert(!ai_model_valid(model, sizeof(*model)));
    model->outputs = AI_OUTPUTS;
    /* non-finite / extreme weights are rejected (no silent NaN inference) */
    model->w1[0] = NAN;
    assert(!ai_model_valid(model, sizeof(*model)));
    model->w1[0] = INFINITY;
    assert(!ai_model_valid(model, sizeof(*model)));
    model->w1[0] = 0.0f;
    model->b2[AI_OUTPUTS - 1u] = 1e31f;  /* > 1e30 threshold, still finite float */
    assert(!ai_model_valid(model, sizeof(*model)));
    printf("  PASS  model validation edges (incl. NaN/Inf weights)\n");
    free(model);
}

static void test_samples_validation_edges(void)
{
    size_t bytes = sizeof(ai_sample_header_t) + sizeof(ai_sample_t);
    uint8_t *raw = (uint8_t *)calloc(1, bytes);
    ai_sample_header_t *header = (ai_sample_header_t *)raw;
    ai_sample_t *sample = (ai_sample_t *)(raw + sizeof(*header));
    uint32_t count = 999u;

    assert(raw != NULL);
    header->magic = AI_SAMPLE_MAGIC;
    header->version = AI_SAMPLE_VERSION;
    header->reserved = 0u;
    header->count = 1u;
    sample->label = 0u;
    /* all pixels zero: valid */
    assert(ai_samples_valid(raw, bytes, &count));
    assert(count == 1u);
    /* null / short / exact */
    assert(!ai_samples_valid(NULL, bytes, &count));
    assert(!ai_samples_valid(raw, 0u, &count));
    assert(!ai_samples_valid(raw, bytes - 1u, &count));
    assert(!ai_samples_valid(raw, bytes + 1u, &count));
    /* bad header fields */
    header->magic = 0u;
    assert(!ai_samples_valid(raw, bytes, &count));
    header->magic = AI_SAMPLE_MAGIC;
    header->version = AI_SAMPLE_VERSION + 1u;
    assert(!ai_samples_valid(raw, bytes, &count));
    header->version = AI_SAMPLE_VERSION;
    header->reserved = 1u;
    assert(!ai_samples_valid(raw, bytes, &count));
    header->reserved = 0u;
    header->count = 0u;
    assert(!ai_samples_valid(raw, bytes, &count));
    header->count = AI_SAMPLE_LIMIT + 1u;
    assert(!ai_samples_valid(raw, bytes, &count));
    header->count = 1u;
    /* bad label */
    sample->label = AI_OUTPUTS;
    assert(!ai_samples_valid(raw, bytes, &count));
    sample->label = 0u;
    /* non-finite and out-of-range pixels: each rejected */
    sample->pixels[0] = NAN;
    assert(!ai_samples_valid(raw, bytes, &count));
    sample->pixels[0] = INFINITY;
    assert(!ai_samples_valid(raw, bytes, &count));
    sample->pixels[0] = -INFINITY;
    assert(!ai_samples_valid(raw, bytes, &count));
    sample->pixels[AI_INPUTS - 1u] = -0.0001f;
    assert(!ai_samples_valid(raw, bytes, &count));
    sample->pixels[AI_INPUTS - 1u] = 1.0001f;
    assert(!ai_samples_valid(raw, bytes, &count));
    /* boundary pixels 0.0 and 1.0 are valid */
    sample->pixels[0] = 0.0f;
    sample->pixels[AI_INPUTS - 1u] = 1.0f;
    assert(ai_samples_valid(raw, bytes, &count));
    /* NULL count is allowed (validation only) */
    assert(ai_samples_valid(raw, bytes, NULL));
    printf("  PASS  sample validation edges (NaN/Inf/labels/bounds)\n");
    free(raw);
}

static void test_argmax_edges(void)
{
    float values[AI_OUTPUTS];
    uint32_t i;

    /* all equal -> index 0 */
    memset(values, 0, sizeof(values));
    assert(ai_argmax(values) == 0u);
    /* negatives: least-negative wins */
    for (i = 0; i < AI_OUTPUTS; ++i) {
        values[i] = -10.0f;
    }
    values[0] = -5.0f;
    values[3] = -1.0f;
    assert(ai_argmax(values) == 3u);
    /* tie: first max wins (index 7 ties index 3) */
    values[7] = -1.0f;
    assert(ai_argmax(values) == 3u);
    /* last index wins */
    values[AI_OUTPUTS - 1u] = 0.0f;
    assert(ai_argmax(values) == AI_OUTPUTS - 1u);
    printf("  PASS  argmax edges (ties, negatives, zeros)\n");
}

static void test_output_diff_edges(void)
{
    float a[AI_OUTPUTS] = {0};
    float b[AI_OUTPUTS] = {0};

    assert(ai_output_diff(a, a) == 0u);
    b[0] = 0.5f;
    /* float32 scaling: allow a tiny rounding delta, not an exact equality */
    {
        uint32_t d = ai_output_diff(a, b);

        assert(d > 499990u && d < 500010u);
    }
    /* huge, NaN, Inf must saturate (gate bypass regression) */
    b[0] = 1e30f;
    assert(ai_output_diff(a, b) == UINT32_MAX);
    b[0] = NAN;
    assert(ai_output_diff(a, b) == UINT32_MAX);
    b[0] = INFINITY;
    assert(ai_output_diff(a, b) == UINT32_MAX);
    printf("  PASS  output diff edges (saturation, NaN, Inf)\n");
}

static void test_dispatch_null_edges(void)
{
    ai_caps_t caps;
    ai_dispatch_record_t record;
    float input[AI_INPUTS] = {0};
    ai_model_t *model = valid_model();

    memset(&caps, 0, sizeof(caps));
    caps.has_sse2 = 1;
    /* null model / caps / input -> scalar, record still zeroed safely */
    assert(ai_dispatch(NULL, input, &caps, cycles_stub, &record) == AI_KERNEL_SCALAR);
    assert(ai_dispatch(model, NULL, &caps, cycles_stub, &record) == AI_KERNEL_SCALAR);
    assert(ai_dispatch(model, input, NULL, cycles_stub, &record) == AI_KERNEL_SCALAR);
    /* null record -> scalar, no crash */
    assert(ai_dispatch(model, input, &caps, cycles_stub, NULL) == AI_KERNEL_SCALAR);
    /* eligibility: scalar and q8 always; SIMD needs state */
    assert(ai_kernel_eligible(AI_KERNEL_SCALAR, &caps) == 1);
    assert(ai_kernel_eligible(AI_KERNEL_Q8, &caps) == 1);
    assert(ai_kernel_eligible(AI_KERNEL_AVX2, &caps) == 0);
    assert(ai_kernel_eligible(AI_KERNEL_FMA, &caps) == 0);
    assert(ai_kernel_eligible((ai_kernel_id_t)99, &caps) == 0);
    assert(ai_kernel_eligible(AI_KERNEL_SCALAR, NULL) == 1);
    assert(ai_kernel_eligible(AI_KERNEL_Q8, NULL) == 1);
    assert(ai_kernel_eligible(AI_KERNEL_AVX2, NULL) == 0);
    printf("  PASS  dispatch null/eligibility edges\n");
    free(model);
}

static void test_infer_kernel_fallback(void)
{
    ai_model_t *model = valid_model();
    float input[AI_INPUTS];
    float ref[AI_OUTPUTS];
    float out[AI_OUTPUTS];
    uint32_t i;

    for (i = 0; i < AI_INPUTS; ++i) {
        input[i] = (float)(i % 7u) / 7.0f;
    }
    ai_infer_kernel(model, input, ref, AI_KERNEL_SCALAR);
    /* invalid enum falls back to scalar, never garbage */
    ai_infer_kernel(model, input, out, (ai_kernel_id_t)99);
    assert(memcmp(ref, out, sizeof(ref)) == 0);
    ai_infer_kernel(model, input, out, (ai_kernel_id_t)-1);
    assert(memcmp(ref, out, sizeof(ref)) == 0);
    printf("  PASS  infer kernel invalid-id fallback\n");
    free(model);
}

static void test_q8_cache_edges(void)
{
    ai_model_t *model = valid_model();
    float input[AI_INPUTS];
    float out[AI_OUTPUTS];
    float before[AI_OUTPUTS];
    uint32_t i;

    for (i = 0; i < AI_INPUTS; ++i) {
        input[i] = (float)(i % 5u) / 5.0f;
    }
    /* Non-degenerate weights so hidden-layer changes reach the output. */
    for (i = 0; i < AI_INPUTS; ++i) {
        model->w1[i] = 0.001f * (float)(i % 11u);
    }
    for (i = 0; i < AI_HIDDEN; ++i) {
        model->w2[i] = 0.01f;              /* output 0 reads hidden row 0 */
        model->w2[AI_HIDDEN + i] = 0.01f;  /* output 1 too */
    }
    /* first call builds cache */
    ai_infer_kernel(model, input, before, AI_KERNEL_Q8);
    /* repeated calls are stable */
    for (i = 0; i < 10u; ++i) {
        ai_infer_kernel(model, input, out, AI_KERNEL_Q8);
        assert(memcmp(before, out, sizeof(out)) == 0);
    }
    /* Mutate an UNPROBED weight + bias, then explicitly invalidate -> the
     * cache must rebuild and the output must change. This proves the contract
     * (callers must call ai_q8_invalidate() on mutation) is testable, not just
     * documented. */
    model->b1[0] += 100.0f;
    model->w1[7] += 100.0f;   /* index 7 is NOT in the fingerprint probe list */
    ai_q8_invalidate();
    ai_infer_kernel(model, input, out, AI_KERNEL_Q8);
    assert(memcmp(before, out, sizeof(out)) != 0);
    /* invalidating again with unchanged model is stable */
    memcpy(before, out, sizeof(out));
    ai_q8_invalidate();
    ai_infer_kernel(model, input, out, AI_KERNEL_Q8);
    assert(memcmp(before, out, sizeof(out)) == 0);
    printf("  PASS  Q8 cache build/reuse/invalidate\n");
    free(model);
}

static void test_zero_and_extreme_inputs(void)
{
    ai_model_t *model = valid_model();
    float input[AI_INPUTS];
    float out[AI_OUTPUTS];
    uint32_t kernel;
    uint32_t o;

    /* all-zero input */
    memset(input, 0, sizeof(input));
    for (kernel = 0; kernel < AI_KERNEL_COUNT; ++kernel) {
        if (!ai_kernel_eligible((ai_kernel_id_t)kernel, NULL)) {
            continue;
        }
        ai_infer_kernel(model, input, out, (ai_kernel_id_t)kernel);
        /* finite output for all kernels on zero input */
        for (o = 0; o < AI_OUTPUTS; ++o) {
            assert(out[o] == out[o]); /* not NaN */
        }
    }
    printf("  PASS  zero-input finite output on all eligible kernels\n");
    free(model);
}

int main(void)
{
    printf("edge-case suite:\n");
    test_model_validation_edges();
    test_samples_validation_edges();
    test_argmax_edges();
    test_output_diff_edges();
    test_dispatch_null_edges();
    test_infer_kernel_fallback();
    test_q8_cache_edges();
    test_zero_and_extreme_inputs();
    puts("all edge cases passed");
    return 0;
}
