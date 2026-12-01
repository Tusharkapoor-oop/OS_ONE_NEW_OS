#include "qwen_runtime.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>

static void fill(float *values, uint32_t count, float value)
{
    uint32_t i;
    for (i = 0; i < count; ++i) {
        values[i] = value;
    }
}

static void test_quant_dots(void)
{
    float input[256];
    float result;
    uint8_t f32[32u * 4u] = {0};
    uint8_t q5[22] = {0};
    uint8_t q8[34] = {0};
    uint8_t q4k[144] = {0};
    uint8_t q6k[210] = {0};
    uint32_t i;

    fill(input, 256u, 1.0f);
    for (i = 0; i < 32u; ++i) {
        uint32_t bits = 0x3f800000u;
        f32[i * 4u] = (uint8_t)bits;
        f32[i * 4u + 1u] = (uint8_t)(bits >> 8);
        f32[i * 4u + 2u] = (uint8_t)(bits >> 16);
        f32[i * 4u + 3u] = (uint8_t)(bits >> 24);
    }
    assert(qwen_quant_dot(QWEN_GGML_F32, f32, input, 32u, &result) ==
           LLM_OK);
    assert(result == 32.0f);

    q5[0] = 0x00u;
    q5[1] = 0x3cu;
    for (i = 0; i < 16u; ++i) {
        q5[6u + i] = 0x88u;
    }
    assert(qwen_quant_dot(QWEN_GGML_Q5_0, q5, input, 32u, &result) ==
           LLM_OK);
    assert(result == -256.0f);

    q8[0] = 0x00u;
    q8[1] = 0x3cu;
    for (i = 0; i < 32u; ++i) {
        q8[2u + i] = 2u;
    }
    assert(qwen_quant_dot(QWEN_GGML_Q8_0, q8, input, 32u, &result) ==
           LLM_OK);
    assert(result == 64.0f);

    q4k[0] = 0x00u;
    q4k[1] = 0x3cu;
    for (i = 0; i < 4u; ++i) {
        q4k[4u + i] = 1u;
        q4k[4u + 8u + i] = 1u;
    }
    for (i = 0; i < 128u; ++i) {
        q4k[16u + i] = 0x11u;
    }
    assert(qwen_quant_dot(QWEN_GGML_Q4_K, q4k, input, 256u, &result) ==
           LLM_OK);
    assert(result == 256.0f);

    q6k[208] = 0x00u;
    q6k[209] = 0x3cu;
    for (i = 0; i < 16u; ++i) {
        q6k[192u + i] = 1u;
    }
    assert(qwen_quant_dot(QWEN_GGML_Q6_K, q6k, input, 256u, &result) ==
           LLM_OK);
    assert(result == -8192.0f);
    assert(qwen_quant_dot(QWEN_GGML_Q4_K, q4k, input, 255u, &result) ==
           LLM_ERR_MODEL_FORMAT);
    assert(qwen_quant_dot(2u, q4k, input, 256u, &result) ==
           LLM_ERR_ARGUMENT);
}

static void test_malformed_headers(void)
{
    qwen_runtime_t runtime;
    uint8_t arena[64];
    uint8_t short_header[8] = {'G', 'G', 'U', 'F', 3u, 0u, 0u, 0u};
    uint8_t unsupported[24] = {
        'G', 'G', 'U', 'F', 4u, 0u, 0u, 0u,
        0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
        0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u
    };

    assert(qwen_runtime_init(&runtime, short_header, sizeof(short_header),
                             arena, sizeof(arena)) == LLM_ERR_MODEL_FORMAT);
    assert(qwen_runtime_init(&runtime, unsupported, sizeof(unsupported),
                             arena, sizeof(arena)) ==
           LLM_ERR_MODEL_UNSUPPORTED);
    assert(qwen_get_metrics(&runtime, 0) == LLM_ERR_ARGUMENT);
}

static void test_actual_model_if_requested(const char *path)
{
    FILE *file;
    long length;
    uint8_t *model;
    void *arena;
    qwen_runtime_t runtime;

    if (!path) {
        return;
    }
    file = fopen(path, "rb");
    assert(file != 0);
    assert(fseek(file, 0, SEEK_END) == 0);
    length = ftell(file);
    assert(length > 0);
    assert(fseek(file, 0, SEEK_SET) == 0);
    model = (uint8_t *)malloc((size_t)length);
    arena = malloc(QWEN_RUNTIME_ARENA_BYTES);
    assert(model != 0 && arena != 0);
    assert(fread(model, 1u, (size_t)length, file) == (size_t)length);
    assert(fclose(file) == 0);
    assert(qwen_runtime_init(&runtime, model, (size_t)length, arena,
                             QWEN_RUNTIME_ARENA_BYTES) == LLM_OK);
    assert(qwen_get_metrics(&runtime, &runtime.metrics) == LLM_OK);
    assert(runtime.embedding.dims[0] == 896u);
    assert(runtime.embedding.dims[1] == 151936u);
    free(arena);
    free(model);
}

int main(int argc, char **argv)
{
    test_quant_dots();
    test_malformed_headers();
    test_actual_model_if_requested(argc > 1 ? argv[1] : 0);
    puts("Qwen runtime tests passed");
    return 0;
}
