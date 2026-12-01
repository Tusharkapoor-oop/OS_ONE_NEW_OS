/*
 * Fuzz harness for the LLM package loader + generation surface (run under
 * ASan/UBSan via scripts/fuzz_and_sanitize.sh). Mutates real model/tokenizer
 * packages and drives init/tokenize/generate with adversarial prompts and
 * limits. Not part of the normal `make test` gate.
 */
#include "llm_runtime.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t rng_state = 0x123456789ABCDEF0ULL;

static uint32_t rnd(void)
{
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return (uint32_t)(rng_state >> 32);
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

static int sink_token(const uint8_t *bytes, size_t length,
                      uint32_t token_index, void *context)
{
    uint32_t *received = (uint32_t *)context;
    (void)bytes; (void)length; (void)token_index;
    *received += 1u;
    return 0;
}

int main(int argc, char **argv)
{
    size_t model_bytes = 0, tok_bytes = 0;
    unsigned char *model_orig, *tok_orig, *model_mut, *tok_mut;
    static uint8_t arena[LLM_RUNTIME_ARENA_BYTES];
    uint32_t iters = (argc > 3) ? (uint32_t)strtoul(argv[3], 0, 0) : 20000u;
    uint32_t i, accepted = 0, gens = 0, inits_ok = 0;

    if (argc < 3) { fprintf(stderr, "usage: fuzz-llm MODEL TOKENIZER [ITERS]\n"); return 2; }
    model_orig = read_file(argv[1], &model_bytes);
    tok_orig = read_file(argv[2], &tok_bytes);
    model_mut = malloc(model_bytes + 64);
    tok_mut = malloc(tok_bytes + 64);

    /* Baseline: pristine packages must initialise. */
    {
        llm_runtime_t rt;
        memset(&rt, 0, sizeof(rt));
        if (llm_runtime_init(&rt, arena, sizeof(arena), model_orig, model_bytes,
                             tok_orig, tok_bytes) != LLM_OK) {
            fprintf(stderr, "pristine packages rejected\n");
            return 2;
        }
    }

    /* Phase 1: mutated packages -> init must fail safely, never crash. */
    for (i = 0; i < iters; ++i) {
        llm_runtime_t rt;
        uint32_t flips = 1u + rnd() % 8u;
        uint32_t j;
        size_t msz, tsz;
        llm_status_t st;

        memcpy(model_mut, model_orig, model_bytes);
        memcpy(tok_mut, tok_orig, tok_bytes);
        for (j = 0; j < flips; ++j) model_mut[rnd() % model_bytes] = (unsigned char)rnd();
        for (j = 0; j < flips; ++j) tok_mut[rnd() % tok_bytes] = (unsigned char)rnd();
        msz = (rnd() % 4u == 0u) ? (size_t)(rnd() % (model_bytes + 64u)) : model_bytes;
        tsz = (rnd() % 4u == 0u) ? (size_t)(rnd() % (tok_bytes + 64u)) : tok_bytes;

        memset(&rt, 0, sizeof(rt));
        st = llm_runtime_init(&rt, arena, sizeof(arena), model_mut, msz, tok_mut, tsz);
        if (st == LLM_OK) ++accepted;
        /* Also tiny/null arenas and null buffers. */
        if ((i & 63u) == 0u) {
            memset(&rt, 0, sizeof(rt));
            (void)llm_runtime_init(&rt, arena, 16u, model_orig, model_bytes,
                                   tok_orig, tok_bytes);
            (void)llm_runtime_init(&rt, 0, 0, model_orig, model_bytes,
                                   tok_orig, tok_bytes);
            (void)llm_runtime_init(&rt, arena, sizeof(arena), 0, 0, 0, 0);
        }
    }
    printf("fuzz-llm phase1: %u mutated-package inits, accepted=%u (checksum rejects rest)\n",
           iters, accepted);

    /* Phase 2: pristine runtime, adversarial prompts/limits/generation. */
    {
        llm_runtime_t rt;
        memset(&rt, 0, sizeof(rt));
        if (llm_runtime_init(&rt, arena, sizeof(arena), model_orig, model_bytes,
                             tok_orig, tok_bytes) != LLM_OK) return 2;
        ++inits_ok;

        for (i = 0; i < (iters / 20u + 1u); ++i) {
            char prompt[LLM_PROMPT_BYTE_LIMIT + 64u];
            uint32_t len = rnd() % (uint32_t)sizeof(prompt);
            uint32_t received = 0;
            uint32_t max_tokens = rnd() % (LLM_OUTPUT_LIMIT + 8u);
            uint32_t tokens[LLM_CONTEXT_LIMIT + 16u], count = 0;
            uint32_t j;

            for (j = 0; j < len; ++j) prompt[j] = (char)(rnd() & 0xFFu);
            (void)llm_tokenize(&rt, prompt, len, tokens, LLM_CONTEXT_LIMIT, &count);
            (void)llm_tokenize(&rt, 0, 0, tokens, 0, &count);
            (void)llm_generate(&rt, prompt, len, max_tokens, sink_token, &received);
            ++gens;
            if ((i & 7u) == 0u) {
                (void)llm_generate(&rt, prompt, len, 0u, sink_token, &received);
                (void)llm_generate(&rt, 0, 0, 4u, sink_token, &received);
                (void)llm_generate(&rt, prompt, len, max_tokens, 0, 0);
                llm_request_cancel(&rt);
                (void)llm_generate(&rt, "a", 1u, 4u, sink_token, &received);
            }
        }
    }
    printf("fuzz-llm phase2: %u adversarial generations OK (inits_ok=%u)\n", gens, inits_ok);

    free(model_orig); free(tok_orig); free(model_mut); free(tok_mut);
    printf("FUZZ-LLM CLEAN (%u iterations)\n", iters);
    return 0;
}
