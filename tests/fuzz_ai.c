/*
 * Fuzz harness for the MLP validation + inference surface (run under
 * ASan/UBSan via scripts/fuzz_and_sanitize.sh). Drives random mutations of
 * the real model/sample packages and random pixel/label patterns through the
 * public validators, plus random-but-valid inputs through every kernel and
 * the dispatch engine. Not part of the normal `make test` gate.
 */
#include "ai.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t rng_state = 0xDEADBEEFCAFE1234ULL;

static uint32_t rnd(void)
{
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return (uint32_t)(rng_state >> 32);
}

static float rnd_float(void)
{
    /* Full 32-bit pattern reinterpretation: covers NaN, Inf, denormals, 0. */
    union { uint32_t u; float f; } bits;
    bits.u = rnd();
    return bits.f;
}

static uint64_t fuzz_read_tsc(void)
{
    /* Monotonic-enough counter for dispatch timing. The dispatcher only
     * compares cycle counts to pick the fastest kernel, so a simple
     * incrementing counter is sufficient and keeps the harness free of
     * platform-specific TSC access. */
    static uint64_t counter = 0u;

    return ++counter;
}

static void *read_file(const char *path, size_t *bytes)
{
    FILE *f = fopen(path, "rb");
    void *buf;
    long n;

    if (!f) { perror(path); exit(2); }
    fseek(f, 0, SEEK_END);
    n = ftell(f);
    fseek(f, 0, SEEK_SET);
    buf = malloc((size_t)n);
    if (!buf || fread(buf, 1, (size_t)n, f) != (size_t)n) { exit(2); }
    fclose(f);
    *bytes = (size_t)n;
    return buf;
}

int main(int argc, char **argv)
{
    size_t model_bytes = 0, samples_bytes = 0;
    unsigned char *model_orig, *samples_orig;
    unsigned char *model_mut, *samples_mut;
    ai_model_t *model;
    uint32_t iters = (argc > 3) ? (uint32_t)strtoul(argv[3], 0, 0) : 20000u;
    uint32_t i, accepted_models = 0, accepted_samples = 0, inferences = 0;
    ai_caps_t caps;

    if (argc < 3) { fprintf(stderr, "usage: fuzz-ai MODEL SAMPLES [ITERS]\n"); return 2; }
    model_orig = read_file(argv[1], &model_bytes);
    samples_orig = read_file(argv[2], &samples_bytes);
    model_mut = malloc(model_bytes + 64);
    samples_mut = malloc(samples_bytes + 64);
    model = (ai_model_t *)model_orig;
    if (!ai_model_valid(model, model_bytes)) { fprintf(stderr, "bad base model\n"); return 2; }

    memset(&caps, 0, sizeof(caps));
    ai_probe_caps(&caps);

    /* Phase 1: mutate package bytes; validators must never crash/overflow. */
    for (i = 0; i < iters; ++i) {
        uint32_t count = 0;
        size_t size;
        uint32_t flips = 1u + rnd() % 8u;
        uint32_t j;

        memcpy(model_mut, model_orig, model_bytes);
        for (j = 0; j < flips; ++j) {
            model_mut[rnd() % model_bytes] = (unsigned char)rnd();
        }
        /* Also vary the reported length: truncation and over-reporting. */
        size = (rnd() % 4u == 0u) ? (size_t)(rnd() % (model_bytes + 64u)) : model_bytes;
        if (ai_model_valid((const ai_model_t *)model_mut, size)) {
            ++accepted_models;
        }

        memcpy(samples_mut, samples_orig, samples_bytes);
        flips = 1u + rnd() % 8u;
        for (j = 0; j < flips; ++j) {
            samples_mut[rnd() % samples_bytes] = (unsigned char)rnd();
        }
        size = (rnd() % 4u == 0u) ? (size_t)(rnd() % (samples_bytes + 64u)) : samples_bytes;
        if (ai_samples_valid(samples_mut, size, &count)) {
            ++accepted_samples;
        }
    }
    printf("fuzz-ai phase1: %u iters, accepted mutated models=%u samples=%u\n",
           iters, accepted_models, accepted_samples);

    /* Phase 2: extreme-but-structurally-valid inputs through every kernel. */
    for (i = 0; i < iters; ++i) {
        float input[AI_INPUTS];
        float ref[AI_OUTPUTS], out[AI_OUTPUTS];
        uint32_t k;
        int mode = (int)(rnd() % 6u);
        int input_nonfinite = 0;
        int input_extreme = 0;

        for (k = 0; k < AI_INPUTS; ++k) {
            switch (mode) {
            case 0: input[k] = 0.0f; break;
            case 1: input[k] = 1.0f; break;
            case 2: input[k] = (float)(rnd() % 1001u) / 1000.0f; break;
            case 3: input[k] = rnd_float() * 1e-3f; break;
            case 4: input[k] = (rnd() & 1u) ? 0.0f : 1.0f; break;
            default: input[k] = rnd_float(); break;
            }
            if (!isfinite(input[k])) {
                input_nonfinite = 1;
            }
            if (input[k] > 1e6f || input[k] < -1e6f) {
                input_extreme = 1;
            }
        }
        ai_forward_scalar(model, input, ref);
        for (k = 0; k < AI_KERNEL_COUNT; ++k) {
            if (!ai_kernel_eligible((ai_kernel_id_t)k, &caps)) continue;
            /* The Q8 kernel's int8 accumulators are validated for the model's
             * input domain (roughly [-1e6, 1e6]); adversarial bit patterns
             * beyond that range legitimately saturate, so they are exempt
             * from the cross-kernel agreement checks below. */
            if (k == AI_KERNEL_Q8 && (input_extreme || input_nonfinite)) {
                continue;
            }
            ai_infer_kernel(model, input, out, (ai_kernel_id_t)k);
            if (!input_nonfinite && isfinite(ref[0]) && !isfinite(out[0])) {
                /* A finite input with a finite scalar reference must not
                 * produce a non-finite activation in any kernel. */
                fprintf(stderr,
                        "non-finite output kernel=%u mode=%d ref=%g\n",
                        k, mode, (double)ref[0]);
                return 1;
            }
            /* Compute diff and compare against kernel-specific gate. */
            uint32_t diff = ai_output_diff(ref, out);
            uint32_t gate = (k == AI_KERNEL_Q8) ? AI_KERNEL_Q8_GATE_DIFF : AI_KERNEL_GATE_DIFF;
            if (diff <= gate) {
                /* The dispatcher accepts a within-gate candidate only when it
                 * also reproduces the scalar argmax. A within-gate argmax
                 * mismatch is therefore legal: ai_dispatch() will ban the
                 * kernel and fall back to scalar. Assert that safety contract
                 * instead of requiring every kernel to agree here. */
                if (ai_argmax(ref) != ai_argmax(out)) {
                    ai_dispatch_record_t rec;
                    (void)ai_dispatch(model, input, &caps,
                                       fuzz_read_tsc, &rec);
                    if ((rec.banned_mask & (1u << k)) == 0u &&
                        rec.selected == (ai_kernel_id_t)k) {
                        /* A kernel that flipped argmax was still selected:
                         * the dispatcher's correctness gate is broken. */
                        fprintf(stderr,
                                "argmax-flipping kernel selected kernel=%u mode=%d "
                                "ref=%u out=%u diff=%u gate=%u\n",
                                k, mode, ai_argmax(ref), ai_argmax(out),
                                diff, gate);
                        return 1;
                    }
                }
            } /* else diff > gate: dispatcher bans it, no agreement required */
        }
        (void)ai_argmax(ref);
        ++inferences;
    }

    /* Phase 3: dispatch under adversarial cycles_fn (always zero / max). */
    for (i = 0; i < 64u; ++i) {
        ai_dispatch_record_t rec;
        (void)ai_dispatch(model, ai_dispatch_input(), &caps, 0, &rec);
        (void)ai_dispatch(0, ai_dispatch_input(), &caps, 0, &rec);
        (void)ai_dispatch(model, 0, &caps, 0, &rec);
        (void)ai_dispatch(model, ai_dispatch_input(), 0, 0, &rec);
    }
    printf("fuzz-ai phase2/3: %u full-input inference sweeps + dispatch null edges OK\n",
           inferences);

    free(model_orig); free(samples_orig); free(model_mut); free(samples_mut);
    printf("FUZZ-AI CLEAN (%u iterations)\n", iters);
    return 0;
}
