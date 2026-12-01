#include "llm_internal.h"

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t header_bytes;
    uint32_t vocab_size;
    uint32_t max_token_length;
    uint32_t records_bytes;
    uint32_t checksum;
} llm_tokenizer_header_t;

static int bytes_equal(const uint8_t *left, const uint8_t *right,
                       uint32_t length)
{
    for (uint32_t i = 0u; i < length; ++i) {
        if (left[i] != right[i]) return 0;
    }
    return 1;
}

int32_t llm_vocab_lookup(const llm_tokenizer_t *tokenizer,
                         const uint8_t *bytes, uint32_t length)
{
    for (uint32_t token = 0u; token < tokenizer->vocab_size; ++token) {
        if (tokenizer->token_lengths[token] == length &&
            bytes_equal(bytes, tokenizer->token_data[token], length)) {
            return (int32_t)token;
        }
    }
    return -1;
}

llm_status_t llm_attach_tokenizer(llm_tokenizer_t *tokenizer,
                                  const void *buffer, size_t bytes,
                                  uint32_t expected_vocab, uint8_t *arena,
                                  size_t capacity, size_t *cursor)
{
    const llm_tokenizer_header_t *header =
        (const llm_tokenizer_header_t *)buffer;
    const uint8_t *record;
    size_t required;
    uint32_t index;

    if (tokenizer == 0 || buffer == 0 || bytes < sizeof(*header) ||
        cursor == 0 || arena == 0) {
        return LLM_ERR_TOKENIZER_SIZE;
    }
    if (header->magic != LLM_TOKENIZER_MAGIC ||
        header->header_bytes != sizeof(*header)) {
        return LLM_ERR_TOKENIZER_FORMAT;
    }
    if (header->version != LLM_FORMAT_VERSION) {
        return LLM_ERR_TOKENIZER_VERSION;
    }
    if (header->vocab_size != expected_vocab ||
        header->max_token_length == 0u ||
        header->records_bytes != bytes - sizeof(*header)) {
        return LLM_ERR_TOKENIZER_FORMAT;
    }
    if (header->checksum != llm_checksum(
            (const uint8_t *)buffer + sizeof(*header), header->records_bytes)) {
        return LLM_ERR_TOKENIZER_FORMAT;
    }
    required = llm_align(*cursor) +
        (size_t)header->vocab_size * (sizeof(uint8_t *) + sizeof(uint32_t) +
                                      sizeof(float));
    if (required > capacity) return LLM_ERR_ARENA_EXHAUSTED;
    *cursor = llm_align(*cursor);
    tokenizer->token_data = (const uint8_t **)(void *)(arena + *cursor);
    *cursor += (size_t)header->vocab_size * sizeof(uint8_t *);
    tokenizer->token_lengths = (uint32_t *)(void *)(arena + *cursor);
    *cursor += (size_t)header->vocab_size * sizeof(uint32_t);
    tokenizer->scores = (float *)(void *)(arena + *cursor);
    *cursor += (size_t)header->vocab_size * sizeof(float);
    record = (const uint8_t *)buffer + sizeof(*header);
    for (index = 0u; index < header->vocab_size; ++index) {
        uint32_t length;

        if ((size_t)(record - (const uint8_t *)buffer) + 8u > bytes) {
            return LLM_ERR_TOKENIZER_SIZE;
        }
        __builtin_memcpy(tokenizer->scores + index, record, sizeof(float));
        __builtin_memcpy(&length, record + 4u, sizeof(length));
        record += 8u;
        if (length > header->max_token_length ||
            (size_t)(record - (const uint8_t *)buffer) + length > bytes) {
            return LLM_ERR_TOKENIZER_FORMAT;
        }
        tokenizer->token_data[index] = record;
        tokenizer->token_lengths[index] = length;
        record += length;
    }
    if (record != (const uint8_t *)buffer + bytes) return LLM_ERR_TOKENIZER_SIZE;
    tokenizer->vocab_size = header->vocab_size;
    tokenizer->max_token_length = header->max_token_length;
    tokenizer->bos_token = tokenizer->vocab_size > 1u ? 1u : 0u;
    tokenizer->eos_token = tokenizer->vocab_size > 2u ? 2u : UINT32_MAX;
    return LLM_OK;
}

static int append_token(uint32_t *tokens, uint32_t capacity, uint32_t *count,
                        uint32_t token)
{
    if (*count >= capacity) return 0;
    tokens[(*count)++] = token;
    return 1;
}

llm_status_t llm_tokenize(const llm_runtime_t *runtime, const char *prompt,
                          size_t bytes, uint32_t *tokens, uint32_t capacity,
                          uint32_t *count)
{
    const llm_tokenizer_t *tokenizer;
    uint32_t used = 0u;
    size_t offset = 0u;
    uint8_t codepoint[4];
    uint32_t codepoint_length = 0u;

    if (runtime == 0 || prompt == 0 || tokens == 0 || count == 0) {
        return LLM_ERR_ARGUMENT;
    }
    tokenizer = &runtime->tokenizer;
    if (runtime->arena == 0 || tokenizer->token_data == 0 ||
        tokenizer->token_lengths == 0 || tokenizer->scores == 0) {
        return LLM_ERR_NOT_INITIALIZED;
    }
    if (bytes > LLM_PROMPT_BYTE_LIMIT) return LLM_ERR_PROMPT_TOO_LONG;
    *count = 0u;
    for (uint32_t i = 0u; i < bytes; ++i) {
        if (prompt[i] == '\0') return LLM_ERR_PROMPT_ENCODING;
    }
    if (!append_token(tokens, capacity, &used, tokenizer->bos_token)) {
        return LLM_ERR_PROMPT_TOO_LONG;
    }
    if (bytes != 0u) {
        int32_t prefix = llm_vocab_lookup(tokenizer, (const uint8_t *)" ", 1u);
        if (prefix < 0 || !append_token(tokens, capacity, &used, (uint32_t)prefix)) {
            return LLM_ERR_PROMPT_TOO_LONG;
        }
    }
    while (offset < bytes) {
        uint8_t byte = (uint8_t)prompt[offset++];
        int32_t id;

        if ((byte & 0xC0u) != 0x80u) codepoint_length = 0u;
        if (codepoint_length < sizeof(codepoint)) {
            codepoint[codepoint_length++] = byte;
        }
        if (offset < bytes && ((uint8_t)prompt[offset] & 0xC0u) == 0x80u &&
            codepoint_length < sizeof(codepoint)) {
            continue;
        }
        id = llm_vocab_lookup(tokenizer, codepoint, codepoint_length);
        if (id >= 0) {
            if (!append_token(tokens, capacity, &used, (uint32_t)id)) {
                return LLM_ERR_PROMPT_TOO_LONG;
            }
        } else {
            for (uint32_t i = 0u; i < codepoint_length; ++i) {
                uint32_t fallback = (uint32_t)codepoint[i] + 3u;
                if (fallback >= tokenizer->vocab_size ||
                    !append_token(tokens, capacity, &used, fallback)) {
                    return LLM_ERR_PROMPT_TOO_LONG;
                }
            }
        }
        codepoint_length = 0u;
    }
    for (;;) {
        float best_score = -10000000000.0f;
        int32_t best_id = -1;
        uint32_t best_index = 0u;
        uint8_t merged[64];

        for (uint32_t i = 0u; i + 1u < used; ++i) {
            uint32_t first = tokens[i];
            uint32_t second = tokens[i + 1u];
            uint32_t left = tokenizer->token_lengths[first];
            uint32_t right = tokenizer->token_lengths[second];
            int32_t id;

            if (left + right > sizeof(merged)) continue;
            for (uint32_t j = 0u; j < left; ++j) {
                merged[j] = tokenizer->token_data[first][j];
            }
            for (uint32_t j = 0u; j < right; ++j) {
                merged[left + j] = tokenizer->token_data[second][j];
            }
            id = llm_vocab_lookup(tokenizer, merged, left + right);
            if (id >= 0 && tokenizer->scores[id] > best_score) {
                best_score = tokenizer->scores[id];
                best_id = id;
                best_index = i;
            }
        }
        if (best_id < 0) break;
        tokens[best_index] = (uint32_t)best_id;
        for (uint32_t i = best_index + 1u; i + 1u < used; ++i) {
            tokens[i] = tokens[i + 1u];
        }
        --used;
    }
    *count = used;
    return LLM_OK;
}

uint32_t llm_decode_token(const llm_runtime_t *runtime, uint32_t previous,
                          uint32_t token, uint8_t *output, uint32_t capacity)
{
    const uint8_t *piece;
    uint32_t length;
    uint32_t offset = 0u;
    uint32_t value = 0u;

    if (runtime == 0 || output == 0 || token >= runtime->model.vocab_size) {
        return 0u;
    }
    piece = runtime->tokenizer.token_data[token];
    length = runtime->tokenizer.token_lengths[token];
    if (previous == runtime->tokenizer.bos_token && length != 0u &&
        piece[0] == ' ') {
        ++piece;
        --length;
    }
    if (length == 6u && piece[0] == '<' && piece[1] == '0' && piece[2] == 'x' &&
        piece[5] == '>') {
        for (uint32_t i = 3u; i < 5u; ++i) {
            uint8_t c = piece[i];
            uint32_t digit = c >= '0' && c <= '9' ? (uint32_t)(c - '0') :
                c >= 'A' && c <= 'F' ? (uint32_t)(c - 'A' + 10u) :
                c >= 'a' && c <= 'f' ? (uint32_t)(c - 'a' + 10u) : 16u;
            if (digit == 16u) return 0u;
            value = value * 16u + digit;
        }
        if (capacity != 0u) output[0] = (uint8_t)value;
        return capacity != 0u ? 1u : 0u;
    }
    if (length > capacity) length = capacity;
    for (offset = 0u; offset < length; ++offset) output[offset] = piece[offset];
    return length;
}
