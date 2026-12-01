#include "llm_runtime.h"

#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t header_bytes;
    uint32_t dim;
    uint32_t hidden_dim;
    uint32_t layers;
    uint32_t heads;
    uint32_t kv_heads;
    uint32_t vocab_size;
    uint32_t seq_flags;
    uint32_t checksum;
} model_header_t;

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t header_bytes;
    uint32_t vocab_size;
    uint32_t max_token_length;
    uint32_t records_bytes;
    uint32_t checksum;
} tokenizer_header_t;

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t vocab_size;
    uint32_t prompts;
    uint32_t steps;
    uint32_t model_checksum;
    uint32_t tokenizer_checksum;
    uint32_t reserved;
} golden_header_t;

static uint8_t arena[LLM_RUNTIME_ARENA_BYTES] __attribute__((aligned(64)));

static uint8_t *read_file(const char *path, size_t *bytes)
{
    FILE *file = fopen(path, "rb");
    uint8_t *data;
    long size;

    assert(file != NULL);
    assert(fseek(file, 0, SEEK_END) == 0);
    size = ftell(file);
    assert(size > 0);
    assert(fseek(file, 0, SEEK_SET) == 0);
    data = (uint8_t *)malloc((size_t)size);
    assert(data != NULL);
    assert(fread(data, 1, (size_t)size, file) == (size_t)size);
    assert(fclose(file) == 0);
    *bytes = (size_t)size;
    return data;
}

static uint32_t get_u32(const uint8_t *data, size_t size, size_t *cursor)
{
    uint32_t value;

    assert(*cursor + 4u <= size);
    memcpy(&value, data + *cursor, 4u);
    *cursor += 4u;
    return value;
}

int main(int argc, char **argv)
{
    size_t model_bytes, tokenizer_bytes, golden_bytes, cursor = 0;
    uint8_t *model_data;
    uint8_t *tokenizer_data;
    uint8_t *golden;
    model_header_t *model;
    tokenizer_header_t *tokenizer;
    golden_header_t header;
    llm_runtime_t runtime = {0};
    uint32_t tokens[LLM_CONTEXT_LIMIT];
    uint32_t prompt_ids[LLM_CONTEXT_LIMIT];
    uint32_t prompt_count = 0;
    uint32_t prompt_bytes = 0;
    const char *prompt = NULL;

    assert(argc == 4);
    model_data = read_file(argv[1], &model_bytes);
    tokenizer_data = read_file(argv[2], &tokenizer_bytes);
    golden = read_file(argv[3], &golden_bytes);
    model = (model_header_t *)(void *)model_data;
    tokenizer = (tokenizer_header_t *)(void *)tokenizer_data;
    memcpy(&header, golden, sizeof(header));
    cursor = sizeof(header);
    assert(header.magic == 0x31474D4Cu && header.version == 1u);
    assert(header.vocab_size == model->vocab_size);
    assert(header.model_checksum == model->checksum);
    assert(header.tokenizer_checksum == tokenizer->checksum);
    assert(llm_runtime_init(&runtime, arena, sizeof(arena), model_data,
                            model_bytes, tokenizer_data, tokenizer_bytes) == LLM_OK);

    for (uint32_t case_index = 0; case_index < header.prompts; ++case_index) {
        uint32_t bytes = get_u32(golden, golden_bytes, &cursor);
        uint32_t count = get_u32(golden, golden_bytes, &cursor);
        const char *text = (const char *)(golden + cursor);
        uint32_t actual_count = 0;

        assert(cursor + bytes + count * 4u <= golden_bytes);
        cursor += bytes;
        assert(llm_tokenize(&runtime, text, bytes, tokens,
                            LLM_CONTEXT_LIMIT, &actual_count) == LLM_OK);
        assert(actual_count == count);
        for (uint32_t i = 0; i < count; ++i) {
            assert(tokens[i] == get_u32(golden, golden_bytes, &cursor));
        }
        if (case_index == 0) {
            prompt = text;
            prompt_bytes = bytes;
            prompt_count = count;
            memcpy(prompt_ids, tokens, count * sizeof(uint32_t));
        }
    }

    {
        float maximum_error = 0.0f;
        uint32_t token = prompt_ids[0];
        for (uint32_t step = 0; step < header.steps; ++step) {
            uint32_t expected_token = get_u32(golden, golden_bytes, &cursor);
            uint32_t position = get_u32(golden, golden_bytes, &cursor);
            uint32_t expected_next = get_u32(golden, golden_bytes, &cursor);
            uint32_t forced = get_u32(golden, golden_bytes, &cursor);
            const float *expected = (const float *)(const void *)(golden + cursor);
            uint32_t next;

            assert(expected_token == token && position == step);
            assert(cursor + header.vocab_size * sizeof(float) <= golden_bytes);
            assert(llm_step(&runtime, token, position) == LLM_OK);
            for (uint32_t i = 0; i < header.vocab_size; ++i) {
                float difference = runtime.logits[i] - expected[i];
                if (difference < 0.0f) difference = -difference;
                if (difference > maximum_error) maximum_error = difference;
            }
            next = position + 1u < prompt_count ? prompt_ids[position + 1u]
                                                : llm_argmax(runtime.logits,
                                                             runtime.model.vocab_size);
            if (!forced) assert(next == expected_next);
            assert(expected_next == next);
            token = next;
            cursor += header.vocab_size * sizeof(float);
        }
        printf("maximum absolute logit error: %.9f\n", (double)maximum_error);
        assert(maximum_error < 0.0005f);
    }
    assert(cursor == golden_bytes);
    free(model_data);
    free(tokenizer_data);
    free(golden);
    (void)prompt;
    (void)prompt_bytes;
    puts("Real TinyStories tokenizer/logit/greedy-token golden tests passed.");
    return 0;
}
