#include "qwen_runtime.h"

#define QWEN_LAYERS 24u
#define QWEN_DIM 896u
#define QWEN_FFN 4864u
#define QWEN_HEADS 14u
#define QWEN_KV_HEADS 2u
#define QWEN_HEAD_SIZE 64u
#define QWEN_KV_DIM 128u
#define QWEN_EOS 151645u
#define QWEN_IM_START 151644u
#define QWEN_TOKEN_HASH_SIZE (1u << 18)
#define QWEN_MERGE_HASH_SIZE (1u << 19)
#define QWEN_SPECIAL_LIMIT 512u
#define QWEN_TOKEN_CAPACITY (QWEN_MAX_PROMPT_BYTES + 512u)
#define QWEN_PI 3.14159265358979323846f
#define QWEN_TAU 6.28318530717958647692f
#define QWEN_SQRT_HEAD 0.125f

typedef struct {
    const uint8_t *bytes;
    size_t length;
    size_t position;
    int failed;
} qwen_reader_t;

typedef struct {
    uint32_t type;
    uint32_t count;
    size_t strings_offset;
} qwen_array_ref_t;

typedef struct {
    uint64_t tensors;
    uint64_t metadata;
    uint64_t merge_count;
    size_t merges_offset;
    uint32_t alignment;
    uint32_t seen_arch;
    uint32_t seen_dim;
    uint32_t seen_ffn;
    uint32_t seen_layers;
    uint32_t seen_heads;
    uint32_t seen_kv_heads;
    uint32_t seen_vocab;
    uint32_t seen_context;
    uint32_t seen_rope;
    uint32_t seen_epsilon;
    uint32_t seen_model;
    uint32_t seen_pre;
    uint32_t seen_bos;
    uint32_t seen_eos;
    uint32_t seen_merges;
    uint32_t seen_tokens;
    uint32_t seen_token_types;
    uint32_t vocab;
    uint32_t context;
    uint32_t bos;
    uint32_t eos;
    uint32_t dim;
    uint32_t ffn;
    uint32_t layers;
    uint32_t heads;
    uint32_t kv_heads;
    float rope;
    float epsilon;
} qwen_metadata_t;

static void qwen_bytes_copy(uint8_t *destination, const uint8_t *source,
                            size_t count)
{
    size_t i;

    for (i = 0; i < count; ++i) {
        destination[i] = source[i];
    }
}

static void qwen_bytes_zero(void *destination, size_t count)
{
    uint8_t *bytes = (uint8_t *)destination;
    size_t i;

    for (i = 0; i < count; ++i) {
        bytes[i] = 0;
    }
}

static int qwen_range(size_t total, size_t offset, size_t count)
{
    return offset <= total && count <= total - offset;
}

static uint16_t qwen_u16(const uint8_t *p)
{
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static uint32_t qwen_u32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint64_t qwen_u64(const uint8_t *p)
{
    return (uint64_t)qwen_u32(p) | ((uint64_t)qwen_u32(p + 4) << 32);
}

static uint32_t qwen_reader_u32(qwen_reader_t *reader)
{
    uint32_t value;

    if (!qwen_range(reader->length, reader->position, 4u)) {
        reader->failed = 1;
        return 0;
    }
    value = qwen_u32(reader->bytes + reader->position);
    reader->position += 4u;
    return value;
}

static uint64_t qwen_reader_u64(qwen_reader_t *reader)
{
    uint64_t value;

    if (!qwen_range(reader->length, reader->position, 8u)) {
        reader->failed = 1;
        return 0;
    }
    value = qwen_u64(reader->bytes + reader->position);
    reader->position += 8u;
    return value;
}

static const uint8_t *qwen_reader_string(qwen_reader_t *reader,
                                         size_t *string_length)
{
    uint64_t length = qwen_reader_u64(reader);
    const uint8_t *result;

    if (reader->failed || length > (uint64_t)(size_t)-1 ||
        !qwen_range(reader->length, reader->position, (size_t)length)) {
        reader->failed = 1;
        *string_length = 0;
        return 0;
    }
    result = reader->bytes + reader->position;
    reader->position += (size_t)length;
    *string_length = (size_t)length;
    return result;
}

static int qwen_equal(const uint8_t *bytes, size_t length, const char *text)
{
    size_t i = 0;

    while (text[i] != '\0') {
        if (i >= length || bytes[i] != (uint8_t)text[i]) {
            return 0;
        }
        ++i;
    }
    return i == length;
}

static uint32_t qwen_float_bits(float value)
{
    union {
        float f;
        uint32_t u;
    } value_bits;

    value_bits.f = value;
    return value_bits.u;
}

static float qwen_bits_float(uint32_t value)
{
    union {
        float f;
        uint32_t u;
    } value_bits;

    value_bits.u = value;
    return value_bits.f;
}

static float qwen_half_float(uint16_t half)
{
    uint32_t sign = ((uint32_t)half & 0x8000u) << 16;
    uint32_t exponent = ((uint32_t)half >> 10) & 0x1fu;
    uint32_t fraction = (uint32_t)half & 0x3ffu;
    uint32_t bits;

    if (exponent == 0u) {
        if (fraction == 0u) {
            bits = sign;
        } else {
            int shift = 0;
            while ((fraction & 0x400u) == 0u) {
                fraction <<= 1;
                ++shift;
            }
            fraction &= 0x3ffu;
            bits = sign | ((uint32_t)(127 - 15 - shift) << 23) |
                   (fraction << 13);
        }
    } else if (exponent == 31u) {
        bits = sign | 0x7f800000u | (fraction << 13);
    } else {
        bits = sign | ((exponent + (127u - 15u)) << 23) |
               (fraction << 13);
    }
    return qwen_bits_float(bits);
}

static int qwen_supported_type(uint32_t type)
{
    return type == QWEN_GGML_F32 || type == QWEN_GGML_Q5_0 ||
           type == QWEN_GGML_Q8_0 || type == QWEN_GGML_Q4_K ||
           type == QWEN_GGML_Q6_K;
}

static uint32_t qwen_block_elements(uint32_t type)
{
    if (type == QWEN_GGML_F32) {
        return 1u;
    }
    if (type == QWEN_GGML_Q5_0 || type == QWEN_GGML_Q8_0) {
        return 32u;
    }
    if (type == QWEN_GGML_Q4_K || type == QWEN_GGML_Q6_K) {
        return 256u;
    }
    return 0u;
}

static uint32_t qwen_block_bytes(uint32_t type)
{
    if (type == QWEN_GGML_F32) {
        return 4u;
    }
    if (type == QWEN_GGML_Q5_0) {
        return 22u;
    }
    if (type == QWEN_GGML_Q8_0) {
        return 34u;
    }
    if (type == QWEN_GGML_Q4_K) {
        return 144u;
    }
    if (type == QWEN_GGML_Q6_K) {
        return 210u;
    }
    return 0u;
}

static float qwen_dot_q5_0(const uint8_t *weights, const float *input)
{
    float scale = qwen_half_float(qwen_u16(weights));
    const uint8_t *qh = weights + 2u;
    const uint8_t *qs = weights + 6u;
    float sum = 0.0f;
    uint32_t i;

    for (i = 0; i < 32u; ++i) {
        uint8_t packed = qs[i & 15u];
        uint32_t low = (i < 16u) ? (packed & 15u) : (packed >> 4);
        uint32_t high = (qh[i >> 3] >> (i & 7u)) & 1u;
        int32_t quant = (int32_t)(low | (high << 4)) - 16;
        sum += (scale * (float)quant) * input[i];
    }
    return sum;
}

static void qwen_k4_scale_min(uint32_t index, const uint8_t *scales,
                              uint32_t *scale, uint32_t *minimum)
{
    if (index < 4u) {
        *scale = scales[index] & 63u;
        *minimum = scales[index + 4u] & 63u;
    } else {
        *scale = (scales[index + 4u] & 15u) |
                 ((uint32_t)(scales[index - 4u] >> 6) << 4);
        *minimum = (scales[index + 4u] >> 4) |
                   ((uint32_t)(scales[index] >> 6) << 4);
    }
}

static float qwen_dot_q4_k(const uint8_t *weights, const float *input)
{
    float d = qwen_half_float(qwen_u16(weights));
    float dmin = qwen_half_float(qwen_u16(weights + 2u));
    const uint8_t *scales = weights + 4u;
    const uint8_t *qs = weights + 16u;
    float sum = 0.0f;
    uint32_t group;

    for (group = 0; group < 8u; ++group) {
        uint32_t scale;
        uint32_t minimum;
        uint32_t i;

        qwen_k4_scale_min(group, scales, &scale, &minimum);
        for (i = 0; i < 32u; ++i) {
            uint8_t packed = qs[(group >> 1) * 32u + i];
            uint32_t quant = (group & 1u) ? (packed >> 4) : (packed & 15u);
            float value = d * (float)scale * (float)quant -
                          dmin * (float)minimum;
            sum += value * input[group * 32u + i];
        }
    }
    return sum;
}

static float qwen_dot_q6_k(const uint8_t *weights, const float *input)
{
    const uint8_t *ql = weights;
    const uint8_t *qh = weights + 128u;
    const int8_t *scales = (const int8_t *)(weights + 192u);
    float d = qwen_half_float(qwen_u16(weights + 208u));
    float sum = 0.0f;
    uint32_t base;

    for (base = 0; base < 256u; base += 128u) {
        uint32_t lane;

        for (lane = 0; lane < 32u; ++lane) {
            uint8_t high = qh[lane];
            uint32_t q0 = (ql[lane] & 15u) | ((high & 3u) << 4);
            uint32_t q1 = (ql[lane + 32u] & 15u) |
                          (((high >> 2) & 3u) << 4);
            uint32_t q2 = (ql[lane] >> 4) | (((high >> 4) & 3u) << 4);
            uint32_t q3 = (ql[lane + 32u] >> 4) |
                          (((high >> 6) & 3u) << 4);
            sum += d * (float)scales[0] *
                   ((int32_t)q0 - 32) * input[base + lane];
            sum += d * (float)scales[2] *
                   ((int32_t)q1 - 32) * input[base + lane + 32u];
            sum += d * (float)scales[4] *
                   ((int32_t)q2 - 32) * input[base + lane + 64u];
            sum += d * (float)scales[6] *
                   ((int32_t)q3 - 32) * input[base + lane + 96u];
        }
        ql += 64u;
        qh += 32u;
        scales += 8u;
    }
    return sum;
}

llm_status_t qwen_quant_dot(uint32_t type, const void *weight_data,
                            const float *input, uint32_t elements,
                            float *result)
{
    const uint8_t *weights = (const uint8_t *)weight_data;
    uint32_t block;
    uint32_t bytes;
    uint32_t offset;
    float sum = 0.0f;
    uint32_t i;

    if (!weight_data || !input || !result || elements == 0u ||
        !qwen_supported_type(type)) {
        return LLM_ERR_ARGUMENT;
    }
    block = qwen_block_elements(type);
    bytes = qwen_block_bytes(type);
    if ((elements % block) != 0u) {
        return LLM_ERR_MODEL_FORMAT;
    }
    for (offset = 0; offset < elements; offset += block) {
        if (type == QWEN_GGML_F32) {
            for (i = 0; i < block; ++i) {
                float value = qwen_bits_float(qwen_u32(weights + i * 4u));
                sum += value * input[offset + i];
            }
        } else if (type == QWEN_GGML_Q5_0) {
            sum += qwen_dot_q5_0(weights, input + offset);
        } else if (type == QWEN_GGML_Q8_0) {
            float scale = qwen_half_float(qwen_u16(weights));
            const int8_t *quant = (const int8_t *)(weights + 2u);
            for (i = 0; i < 32u; ++i) {
                sum += scale * (float)quant[i] * input[offset + i];
            }
        } else if (type == QWEN_GGML_Q4_K) {
            sum += qwen_dot_q4_k(weights, input + offset);
        } else {
            sum += qwen_dot_q6_k(weights, input + offset);
        }
        weights += bytes;
    }
    *result = sum;
    return LLM_OK;
}

static void *qwen_arena_alloc(qwen_runtime_t *runtime, size_t bytes)
{
    uintptr_t base;
    uintptr_t aligned;
    size_t padding;
    size_t start;

    if (bytes == 0u) {
        return 0;
    }
    base = (uintptr_t)runtime->arena + runtime->arena_used;
    aligned = (base + 63u) & ~(uintptr_t)63u;
    padding = (size_t)(aligned - base);
    if (runtime->arena_used > runtime->arena_capacity ||
        padding > runtime->arena_capacity - runtime->arena_used) {
        return 0;
    }
    start = runtime->arena_used + padding;
    if (bytes > runtime->arena_capacity - start) {
        return 0;
    }
    runtime->arena_used = start + bytes;
    if (runtime->arena_used > runtime->arena_peak) {
        runtime->arena_peak = runtime->arena_used;
    }
    return (void *)aligned;
}

static uint32_t qwen_hash_bytes(const uint8_t *bytes, size_t length)
{
    uint32_t hash = 2166136261u;
    size_t i;

    for (i = 0; i < length; ++i) {
        hash = (hash ^ bytes[i]) * 16777619u;
    }
    return hash;
}

static uint32_t qwen_token_lookup(const qwen_runtime_t *runtime,
                                  const uint8_t *bytes, size_t length)
{
    uint32_t slot = qwen_hash_bytes(bytes, length) &
                    (QWEN_TOKEN_HASH_SIZE - 1u);
    uint32_t attempts;

    for (attempts = 0; attempts < QWEN_TOKEN_HASH_SIZE; ++attempts) {
        uint32_t stored = runtime->token_hash_slots[slot];
        uint32_t id;

        if (stored == 0u) {
            return UINT32_MAX;
        }
        id = stored - 1u;
        if (runtime->token_lengths[id] == length) {
            size_t i;
            for (i = 0; i < length; ++i) {
                if (runtime->token_data[id][i] != bytes[i]) {
                    break;
                }
            }
            if (i == length) {
                return id;
            }
        }
        slot = (slot + 1u) & (QWEN_TOKEN_HASH_SIZE - 1u);
    }
    return UINT32_MAX;
}

static int qwen_token_hash_insert(qwen_runtime_t *runtime, uint32_t id)
{
    uint32_t slot = qwen_hash_bytes(runtime->token_data[id],
                                    runtime->token_lengths[id]) &
                    (QWEN_TOKEN_HASH_SIZE - 1u);
    uint32_t attempts;

    for (attempts = 0; attempts < QWEN_TOKEN_HASH_SIZE; ++attempts) {
        uint32_t stored = runtime->token_hash_slots[slot];
        if (stored == 0u) {
            runtime->token_hash_slots[slot] = id + 1u;
            return 1;
        }
        if (runtime->token_lengths[stored - 1u] ==
                runtime->token_lengths[id] &&
            qwen_token_lookup(runtime, runtime->token_data[id],
                              runtime->token_lengths[id]) == stored - 1u) {
            return 1;
        }
        slot = (slot + 1u) & (QWEN_TOKEN_HASH_SIZE - 1u);
    }
    return 0;
}

static uint64_t qwen_pair_key(uint32_t left, uint32_t right)
{
    return ((uint64_t)(left + 1u) << 32) | (uint64_t)(right + 1u);
}

static uint32_t qwen_pair_hash(uint64_t key)
{
    key ^= key >> 30;
    key *= 0xbf58476d1ce4e5b9ull;
    key ^= key >> 27;
    key *= 0x94d049bb133111ebull;
    key ^= key >> 31;
    return (uint32_t)key & (QWEN_MERGE_HASH_SIZE - 1u);
}

static uint32_t qwen_merge_rank(const qwen_runtime_t *runtime,
                                uint32_t left, uint32_t right,
                                uint32_t *output)
{
    uint64_t key = qwen_pair_key(left, right);
    uint32_t slot = qwen_pair_hash(key);
    uint32_t attempts;

    for (attempts = 0; attempts < QWEN_MERGE_HASH_SIZE; ++attempts) {
        if (runtime->merge_keys[slot] == 0u) {
            return UINT32_MAX;
        }
        if (runtime->merge_keys[slot] == key) {
            *output = runtime->merge_outputs[slot];
            return runtime->merge_ranks[slot];
        }
        slot = (slot + 1u) & (QWEN_MERGE_HASH_SIZE - 1u);
    }
    return UINT32_MAX;
}

static int qwen_merge_insert(qwen_runtime_t *runtime, uint32_t left,
                             uint32_t right, uint32_t rank,
                             uint32_t output)
{
    uint64_t key = qwen_pair_key(left, right);
    uint32_t slot = qwen_pair_hash(key);
    uint32_t attempts;

    for (attempts = 0; attempts < QWEN_MERGE_HASH_SIZE; ++attempts) {
        if (runtime->merge_keys[slot] == 0u ||
            runtime->merge_keys[slot] == key) {
            runtime->merge_keys[slot] = key;
            runtime->merge_ranks[slot] = rank;
            runtime->merge_outputs[slot] = output;
            return 1;
        }
        slot = (slot + 1u) & (QWEN_MERGE_HASH_SIZE - 1u);
    }
    return 0;
}

static uint32_t qwen_type_size(uint32_t type)
{
    if (type == 0u || type == 1u || type == 7u) {
        return 1u;
    }
    if (type == 2u || type == 3u) {
        return 2u;
    }
    if (type == 4u || type == 5u || type == 6u) {
        return 4u;
    }
    if (type == 10u || type == 11u || type == 12u) {
        return 8u;
    }
    return 0u;
}

static int qwen_skip_array(qwen_reader_t *reader, uint32_t element_type,
                           uint64_t count)
{
    uint64_t i;

    if (element_type == 8u) {
        for (i = 0; i < count; ++i) {
            size_t length;
            (void)qwen_reader_string(reader, &length);
            if (reader->failed) {
                return 0;
            }
        }
        return 1;
    }
    if (element_type == 9u || qwen_type_size(element_type) == 0u ||
        count > (uint64_t)(size_t)-1 / qwen_type_size(element_type)) {
        reader->failed = 1;
        return 0;
    }
    {
        size_t bytes = (size_t)count * qwen_type_size(element_type);
        if (!qwen_range(reader->length, reader->position, bytes)) {
            reader->failed = 1;
            return 0;
        }
        reader->position += bytes;
    }
    return 1;
}

static int qwen_metadata_number(qwen_reader_t *reader, uint32_t type,
                                uint64_t *integer, float *floating)
{
    size_t bytes = qwen_type_size(type);
    const uint8_t *data;

    if (bytes == 0u || !qwen_range(reader->length, reader->position, bytes)) {
        reader->failed = 1;
        return 0;
    }
    data = reader->bytes + reader->position;
    reader->position += bytes;
    if (type == 6u) {
        *floating = qwen_bits_float(qwen_u32(data));
    } else if (type == 12u) {
        *floating = qwen_bits_float((uint32_t)qwen_u64(data));
    } else if (type == 0u || type == 7u) {
        *integer = data[0];
    } else if (type == 1u) {
        *integer = (uint64_t)(int64_t)(int8_t)data[0];
    } else if (type == 2u) {
        *integer = qwen_u16(data);
    } else if (type == 3u) {
        *integer = (uint64_t)(int64_t)(int16_t)qwen_u16(data);
    } else if (type == 4u) {
        *integer = qwen_u32(data);
    } else if (type == 5u) {
        *integer = (uint64_t)(int64_t)(int32_t)qwen_u32(data);
    } else {
        *integer = qwen_u64(data);
    }
    return 1;
}

static int qwen_metadata_parse(qwen_runtime_t *runtime,
                               qwen_reader_t *reader,
                               qwen_metadata_t *metadata)
{
    uint64_t entry;

    for (entry = 0; entry < metadata->metadata; ++entry) {
        size_t key_length;
        const uint8_t *key = qwen_reader_string(reader, &key_length);
        uint32_t type = qwen_reader_u32(reader);
        int is_tokens = qwen_equal(key, key_length, "tokenizer.ggml.tokens");
        int is_token_types =
            qwen_equal(key, key_length, "tokenizer.ggml.token_type");
        int is_merges = qwen_equal(key, key_length, "tokenizer.ggml.merges");

        if (reader->failed) {
            return 0;
        }
        if (type == 8u) {
            size_t value_length;
            const uint8_t *value = qwen_reader_string(reader, &value_length);
            if (qwen_equal(key, key_length, "general.architecture")) {
                if (!qwen_equal(value, value_length, "qwen2")) {
                    return -1;
                }
                metadata->seen_arch = 1u;
            } else if (qwen_equal(key, key_length, "tokenizer.ggml.model")) {
                if (!qwen_equal(value, value_length, "gpt2")) {
                    return -1;
                }
                metadata->seen_model = 1u;
            } else if (qwen_equal(key, key_length, "tokenizer.ggml.pre")) {
                if (!qwen_equal(value, value_length, "qwen2")) {
                    return -1;
                }
                metadata->seen_pre = 1u;
            }
        } else if (type == 9u) {
            uint32_t element_type = qwen_reader_u32(reader);
            uint64_t count = qwen_reader_u64(reader);
            if (reader->failed) {
                return 0;
            }
            if (is_tokens) {
                uint64_t i;
                if (element_type != 8u || count != QWEN_VOCAB_SIZE ||
                    metadata->seen_tokens) {
                    return -1;
                }
                for (i = 0; i < count; ++i) {
                    size_t length;
                    const uint8_t *token =
                        qwen_reader_string(reader, &length);
                    if (reader->failed || length > UINT32_MAX) {
                        return 0;
                    }
                    runtime->token_data[i] = token;
                    runtime->token_lengths[i] = (uint32_t)length;
                }
                metadata->vocab = (uint32_t)count;
                metadata->seen_tokens = 1u;
            } else if (is_token_types) {
                uint64_t i;
                if (element_type != 4u || count != QWEN_VOCAB_SIZE ||
                    metadata->seen_token_types) {
                    return -1;
                }
                for (i = 0; i < count; ++i) {
                    runtime->token_types[i] = qwen_reader_u32(reader);
                    if (reader->failed) {
                        return 0;
                    }
                }
                metadata->seen_token_types = 1u;
            } else if (is_merges) {
                if (element_type != 8u || count == 0u ||
                    count >= QWEN_MERGE_HASH_SIZE || metadata->seen_merges) {
                    return -1;
                }
                metadata->merges_offset = reader->position;
                metadata->merge_count = count;
                metadata->seen_merges = 1u;
                if (!qwen_skip_array(reader, element_type, count)) {
                    return 0;
                }
            } else if (!qwen_skip_array(reader, element_type, count)) {
                return 0;
            }
        } else {
            uint64_t integer = 0u;
            float floating = 0.0f;
            if (!qwen_metadata_number(reader, type, &integer, &floating)) {
                return 0;
            }
            if (qwen_equal(key, key_length, "general.alignment")) {
                if (integer > UINT32_MAX) {
                    return -1;
                }
                metadata->alignment = (uint32_t)integer;
            } else if (qwen_equal(key, key_length, "qwen2.embedding_length")) {
                metadata->dim = (uint32_t)integer;
                metadata->seen_dim = 1u;
            } else if (qwen_equal(key, key_length, "qwen2.feed_forward_length")) {
                metadata->ffn = (uint32_t)integer;
                metadata->seen_ffn = 1u;
            } else if (qwen_equal(key, key_length, "qwen2.block_count")) {
                metadata->layers = (uint32_t)integer;
                metadata->seen_layers = 1u;
            } else if (qwen_equal(key, key_length, "qwen2.attention.head_count")) {
                metadata->heads = (uint32_t)integer;
                metadata->seen_heads = 1u;
            } else if (qwen_equal(key, key_length,
                                  "qwen2.attention.head_count_kv")) {
                metadata->kv_heads = (uint32_t)integer;
                metadata->seen_kv_heads = 1u;
            } else if (qwen_equal(key, key_length, "qwen2.context_length")) {
                metadata->context = (uint32_t)integer;
                metadata->seen_context = 1u;
            } else if (qwen_equal(key, key_length, "qwen2.rope.freq_base")) {
                metadata->rope = floating;
                metadata->seen_rope = 1u;
            } else if (qwen_equal(key, key_length,
                                  "qwen2.attention.layer_norm_rms_epsilon")) {
                metadata->epsilon = floating;
                metadata->seen_epsilon = 1u;
            } else if (qwen_equal(key, key_length,
                                  "tokenizer.ggml.vocab_size")) {
                metadata->vocab = (uint32_t)integer;
                metadata->seen_vocab = 1u;
            } else if (qwen_equal(key, key_length,
                                  "tokenizer.ggml.bos_token_id")) {
                metadata->bos = (uint32_t)integer;
                metadata->seen_bos = 1u;
            } else if (qwen_equal(key, key_length,
                                  "tokenizer.ggml.eos_token_id")) {
                metadata->eos = (uint32_t)integer;
                metadata->seen_eos = 1u;
            }
        }
        if (reader->failed) {
            return 0;
        }
    }
    if (!metadata->alignment) {
        metadata->alignment = 32u;
    }
    if (!metadata->seen_arch || !metadata->seen_dim || !metadata->seen_ffn ||
        !metadata->seen_layers || !metadata->seen_heads ||
        !metadata->seen_kv_heads || !metadata->seen_context ||
        !metadata->seen_rope || !metadata->seen_epsilon ||
        !metadata->seen_model || !metadata->seen_pre ||
        !metadata->seen_bos || !metadata->seen_eos ||
        !metadata->seen_merges || !metadata->seen_tokens ||
        !metadata->seen_token_types || metadata->vocab != QWEN_VOCAB_SIZE ||
        metadata->dim != QWEN_DIM || metadata->ffn != QWEN_FFN ||
        metadata->layers != QWEN_LAYERS || metadata->heads != QWEN_HEADS ||
        metadata->kv_heads != QWEN_KV_HEADS ||
        metadata->context != QWEN_CONTEXT_SIZE ||
        metadata->bos != 151643u || metadata->eos != QWEN_EOS ||
        metadata->rope != 1000000.0f ||
        metadata->epsilon < 0.0000009f || metadata->epsilon > 0.0000011f ||
        metadata->alignment < 8u ||
        (metadata->alignment & (metadata->alignment - 1u)) != 0u) {
        return -1;
    }
    return 1;
}

static int qwen_tensor_data_bytes(uint32_t type, uint64_t elements,
                                  size_t *bytes)
{
    uint32_t block = qwen_block_elements(type);
    uint32_t block_bytes = qwen_block_bytes(type);
    uint64_t blocks;

    if (block == 0u || block_bytes == 0u || elements == 0u ||
        (elements % block) != 0u) {
        return 0;
    }
    blocks = elements / block;
    if (blocks > (uint64_t)(size_t)-1 / block_bytes) {
        return 0;
    }
    *bytes = (size_t)blocks * block_bytes;
    return 1;
}

static int qwen_tensor_shape(const qwen_tensor_t *tensor, uint32_t dims,
                             uint64_t dim0, uint64_t dim1, int f32_only)
{
    if (tensor->dimensions != dims || tensor->dims[0] != dim0 ||
        (dims == 2u && tensor->dims[1] != dim1)) {
        return 0;
    }
    if (f32_only) {
        return tensor->type == QWEN_GGML_F32;
    }
    return qwen_supported_type(tensor->type);
}

static int qwen_name_starts(const uint8_t *name, size_t length,
                            const char *prefix)
{
    size_t i = 0;

    while (prefix[i] != '\0') {
        if (i >= length || name[i] != (uint8_t)prefix[i]) {
            return 0;
        }
        ++i;
    }
    return 1;
}

static int qwen_name_is(const uint8_t *name, size_t length, const char *text)
{
    return qwen_equal(name, length, text);
}

static int qwen_parse_layer_name(const uint8_t *name, size_t length,
                                 uint32_t *layer, size_t *suffix_offset)
{
    size_t position = 4u;
    uint32_t value = 0u;

    if (!qwen_name_starts(name, length, "blk.")) {
        return 0;
    }
    if (position >= length || name[position] < '0' || name[position] > '9') {
        return -1;
    }
    while (position < length && name[position] >= '0' &&
           name[position] <= '9') {
        uint32_t digit = (uint32_t)(name[position] - '0');
        if (value > (UINT32_MAX - digit) / 10u) {
            return -1;
        }
        value = value * 10u + digit;
        ++position;
    }
    if (position >= length || name[position] != '.' || value >= QWEN_LAYERS) {
        return -1;
    }
    *layer = value;
    *suffix_offset = position + 1u;
    return 1;
}

static int qwen_set_layer_tensor(qwen_layer_t *layer, const uint8_t *suffix,
                                 size_t length, const qwen_tensor_t *tensor)
{
#define QWEN_ASSIGN_TENSOR(name, field)                                      \
    if (qwen_name_is(suffix, length, name)) {                                \
        if (layer->field.data) {                                             \
            return 0;                                                        \
        }                                                                    \
        layer->field = *tensor;                                              \
        return 1;                                                            \
    }
    QWEN_ASSIGN_TENSOR("attn_norm.weight", attn_norm)
    QWEN_ASSIGN_TENSOR("attn_q.weight", q_weight)
    QWEN_ASSIGN_TENSOR("attn_q.bias", q_bias)
    QWEN_ASSIGN_TENSOR("attn_k.weight", k_weight)
    QWEN_ASSIGN_TENSOR("attn_k.bias", k_bias)
    QWEN_ASSIGN_TENSOR("attn_v.weight", v_weight)
    QWEN_ASSIGN_TENSOR("attn_v.bias", v_bias)
    QWEN_ASSIGN_TENSOR("attn_output.weight", attn_output)
    QWEN_ASSIGN_TENSOR("ffn_norm.weight", ffn_norm)
    QWEN_ASSIGN_TENSOR("ffn_gate.weight", ffn_gate)
    QWEN_ASSIGN_TENSOR("ffn_up.weight", ffn_up)
    QWEN_ASSIGN_TENSOR("ffn_down.weight", ffn_down)
#undef QWEN_ASSIGN_TENSOR
    return 0;
}

static int qwen_set_tensor(qwen_runtime_t *runtime, const uint8_t *name,
                           size_t length, const qwen_tensor_t *tensor)
{
    uint32_t layer_index;
    size_t suffix_offset;
    int layer_name = qwen_parse_layer_name(name, length, &layer_index,
                                           &suffix_offset);

    if (layer_name < 0) {
        return 0;
    }
    if (layer_name > 0) {
        return qwen_set_layer_tensor(&runtime->layers[layer_index],
                                     name + suffix_offset,
                                     length - suffix_offset, tensor);
    }
    if (qwen_name_is(name, length, "token_embd.weight")) {
        if (runtime->embedding.data) {
            return 0;
        }
        runtime->embedding = *tensor;
        return 1;
    }
    if (qwen_name_is(name, length, "output_norm.weight")) {
        if (runtime->output_norm.data) {
            return 0;
        }
        runtime->output_norm = *tensor;
        return 1;
    }
    return 0;
}

static int qwen_validate_tensor_shapes(qwen_runtime_t *runtime)
{
    uint32_t i;

    if (!qwen_tensor_shape(&runtime->embedding, 2u, QWEN_DIM,
                           QWEN_VOCAB_SIZE, 0) ||
        !qwen_tensor_shape(&runtime->output_norm, 1u, QWEN_DIM, 0u, 1)) {
        return 0;
    }
    for (i = 0; i < QWEN_LAYERS; ++i) {
        qwen_layer_t *layer = &runtime->layers[i];
        if (!qwen_tensor_shape(&layer->attn_norm, 1u, QWEN_DIM, 0u, 1) ||
            !qwen_tensor_shape(&layer->q_weight, 2u, QWEN_DIM, QWEN_DIM, 0) ||
            !qwen_tensor_shape(&layer->q_bias, 1u, QWEN_DIM, 0u, 1) ||
            !qwen_tensor_shape(&layer->k_weight, 2u, QWEN_DIM, QWEN_KV_DIM, 0) ||
            !qwen_tensor_shape(&layer->k_bias, 1u, QWEN_KV_DIM, 0u, 1) ||
            !qwen_tensor_shape(&layer->v_weight, 2u, QWEN_DIM, QWEN_KV_DIM, 0) ||
            !qwen_tensor_shape(&layer->v_bias, 1u, QWEN_KV_DIM, 0u, 1) ||
            !qwen_tensor_shape(&layer->attn_output, 2u, QWEN_DIM,
                               QWEN_DIM, 0) ||
            !qwen_tensor_shape(&layer->ffn_norm, 1u, QWEN_DIM, 0u, 1) ||
            !qwen_tensor_shape(&layer->ffn_gate, 2u, QWEN_DIM, QWEN_FFN, 0) ||
            !qwen_tensor_shape(&layer->ffn_up, 2u, QWEN_DIM, QWEN_FFN, 0) ||
            !qwen_tensor_shape(&layer->ffn_down, 2u, QWEN_FFN,
                               QWEN_DIM, 0)) {
            return 0;
        }
    }
    return 1;
}

static int qwen_parse_tensors(qwen_runtime_t *runtime,
                              qwen_reader_t *reader,
                              uint64_t tensor_count, uint32_t alignment)
{
    uint64_t index;
    size_t data_start;

    for (index = 0; index < tensor_count; ++index) {
        size_t name_length;
        const uint8_t *name = qwen_reader_string(reader, &name_length);
        uint32_t dimensions = qwen_reader_u32(reader);
        uint64_t shape[2] = {0u, 0u};
        uint64_t elements = 1u;
        uint32_t d;
        uint32_t type;
        uint64_t offset;
        qwen_tensor_t tensor;
        size_t data_bytes;

        if (reader->failed || name_length == 0u || dimensions == 0u ||
            dimensions > 2u) {
            return 0;
        }
        for (d = 0; d < dimensions; ++d) {
            shape[d] = qwen_reader_u64(reader);
            if (shape[d] == 0u || elements > UINT64_MAX / shape[d]) {
                return 0;
            }
            elements *= shape[d];
        }
        type = qwen_reader_u32(reader);
        offset = qwen_reader_u64(reader);
        if (reader->failed || !qwen_supported_type(type) ||
            !qwen_tensor_data_bytes(type, elements, &data_bytes) ||
            offset % alignment != 0u) {
            return 0;
        }
        if (offset >= (uint64_t)(size_t)-1) {
            return 0;
        }
        tensor.data = (const uint8_t *)(uintptr_t)((size_t)offset + 1u);
        tensor.bytes = data_bytes;
        tensor.elements = elements;
        tensor.dims[0] = shape[0];
        tensor.dims[1] = shape[1];
        tensor.dimensions = dimensions;
        tensor.type = type;
        if (!qwen_set_tensor(runtime, name, name_length, &tensor)) {
            return 0;
        }
    }
    data_start = reader->position;
    if (data_start > (size_t)-1 - (alignment - 1u)) {
        return 0;
    }
    data_start = (data_start + alignment - 1u) & ~(size_t)(alignment - 1u);
    if (data_start > runtime->model_bytes) {
        return 0;
    }
    reader->position = data_start;

    /* Convert validated descriptor-relative offsets to bounded blob pointers. */
#define QWEN_FIX_TENSOR(t)                                                    \
    do {                                                                     \
        size_t tensor_offset = (size_t)(uintptr_t)(t).data - 1u;              \
        if (!qwen_range(runtime->model_bytes - data_start, tensor_offset,   \
                        (t).bytes)) {                                       \
            return 0;                                                        \
        }                                                                    \
        (t).data = runtime->model_blob + data_start + tensor_offset;        \
    } while (0)
    QWEN_FIX_TENSOR(runtime->embedding);
    QWEN_FIX_TENSOR(runtime->output_norm);
    for (index = 0; index < QWEN_LAYERS; ++index) {
        qwen_layer_t *layer = &runtime->layers[index];
        QWEN_FIX_TENSOR(layer->attn_norm);
        QWEN_FIX_TENSOR(layer->q_weight);
        QWEN_FIX_TENSOR(layer->q_bias);
        QWEN_FIX_TENSOR(layer->k_weight);
        QWEN_FIX_TENSOR(layer->k_bias);
        QWEN_FIX_TENSOR(layer->v_weight);
        QWEN_FIX_TENSOR(layer->v_bias);
        QWEN_FIX_TENSOR(layer->attn_output);
        QWEN_FIX_TENSOR(layer->ffn_norm);
        QWEN_FIX_TENSOR(layer->ffn_gate);
        QWEN_FIX_TENSOR(layer->ffn_up);
        QWEN_FIX_TENSOR(layer->ffn_down);
    }
#undef QWEN_FIX_TENSOR
    return qwen_validate_tensor_shapes(runtime);
}

static uint32_t qwen_encode_codepoint(uint32_t codepoint, uint8_t output[4])
{
    if (codepoint < 0x80u) {
        output[0] = (uint8_t)codepoint;
        return 1u;
    }
    if (codepoint < 0x800u) {
        output[0] = (uint8_t)(0xc0u | (codepoint >> 6));
        output[1] = (uint8_t)(0x80u | (codepoint & 0x3fu));
        return 2u;
    }
    if (codepoint < 0x10000u) {
        output[0] = (uint8_t)(0xe0u | (codepoint >> 12));
        output[1] = (uint8_t)(0x80u | ((codepoint >> 6) & 0x3fu));
        output[2] = (uint8_t)(0x80u | (codepoint & 0x3fu));
        return 3u;
    }
    output[0] = (uint8_t)(0xf0u | (codepoint >> 18));
    output[1] = (uint8_t)(0x80u | ((codepoint >> 12) & 0x3fu));
    output[2] = (uint8_t)(0x80u | ((codepoint >> 6) & 0x3fu));
    output[3] = (uint8_t)(0x80u | (codepoint & 0x3fu));
    return 4u;
}

static uint32_t qwen_byte_codepoint(uint32_t value)
{
    uint32_t codepoint = 0u;
    uint32_t missing = 0u;
    uint32_t byte;

    for (byte = 0; byte < 256u; ++byte) {
        int kept = (byte >= 33u && byte <= 126u) ||
                   (byte >= 161u && byte <= 172u) ||
                   (byte >= 174u && byte <= 255u);
        if (kept) {
            if (byte == value) {
                return byte;
            }
        } else {
            if (byte == value) {
                return 256u + missing;
            }
            ++missing;
        }
    }
    return codepoint;
}

static int qwen_tokenizer_build(qwen_runtime_t *runtime,
                                const qwen_metadata_t *metadata,
                                const uint8_t *model)
{
    uint32_t id;
    uint8_t encoded[4];
    uint8_t combined[1024];
    qwen_reader_t merges;
    uint64_t rank;

    for (id = 0; id < runtime->vocab_size; ++id) {
        uint32_t type = runtime->token_types[id];
        if (type > 6u || runtime->token_lengths[id] > 65535u ||
            !qwen_token_hash_insert(runtime, id)) {
            return 0;
        }
        if ((type == 3u || type == 4u) &&
            runtime->special_count < QWEN_SPECIAL_LIMIT) {
            runtime->special_tokens[runtime->special_count++] = id;
        }
    }
    for (id = 0; id < 256u; ++id) {
        uint32_t byte_length = qwen_encode_codepoint(
            qwen_byte_codepoint(id), encoded);
        uint32_t token = qwen_token_lookup(runtime, encoded, byte_length);
        if (token == UINT32_MAX) {
            return 0;
        }
        runtime->byte_tokens[id] = token;
    }
    if (runtime->vocab_size <= QWEN_IM_START ||
        runtime->token_types[QWEN_IM_START] != 3u ||
        !qwen_equal(runtime->token_data[QWEN_IM_START],
                    runtime->token_lengths[QWEN_IM_START], "<|im_start|>") ||
        runtime->token_types[QWEN_EOS] != 3u ||
        !qwen_equal(runtime->token_data[QWEN_EOS],
                    runtime->token_lengths[QWEN_EOS], "<|im_end|>")) {
        return 0;
    }
    merges.bytes = model;
    merges.length = runtime->model_bytes;
    merges.position = metadata->merges_offset;
    merges.failed = 0;
    for (rank = 0; rank < metadata->merge_count; ++rank) {
        size_t length;
        const uint8_t *merge = qwen_reader_string(&merges, &length);
        size_t split = 0u;
        uint32_t left;
        uint32_t right;
        uint32_t output;
        size_t left_length;
        size_t right_length;

        if (merges.failed) {
            return 0;
        }
        while (split < length && merge[split] != ' ') {
            ++split;
        }
        if (split == 0u || split >= length - 1u ||
            split + 1u >= length) {
            return 0;
        }
        left = qwen_token_lookup(runtime, merge, split);
        right = qwen_token_lookup(runtime, merge + split + 1u,
                                  length - split - 1u);
        if (left == UINT32_MAX || right == UINT32_MAX) {
            return 0;
        }
        left_length = runtime->token_lengths[left];
        right_length = runtime->token_lengths[right];
        if (left_length + right_length > sizeof(combined)) {
            return 0;
        }
        qwen_bytes_copy(combined, runtime->token_data[left], left_length);
        qwen_bytes_copy(combined + left_length, runtime->token_data[right],
                        right_length);
        output = qwen_token_lookup(runtime, combined,
                                   left_length + right_length);
        if (output == UINT32_MAX ||
            !qwen_merge_insert(runtime, left, right, (uint32_t)rank,
                               output)) {
            return 0;
        }
    }
    runtime->merge_capacity = QWEN_MERGE_HASH_SIZE;
    return 1;
}

static int qwen_runtime_storage_init(qwen_runtime_t *runtime)
{
#define QWEN_ALLOC(field, count, type)                                        \
    do {                                                                     \
        runtime->field = (type *)qwen_arena_alloc(                           \
            runtime, (size_t)(count) * sizeof(type));                        \
        if (!runtime->field) {                                               \
            return 0;                                                        \
        }                                                                    \
    } while (0)
    QWEN_ALLOC(token_data, QWEN_VOCAB_SIZE, const uint8_t *);
    QWEN_ALLOC(token_lengths, QWEN_VOCAB_SIZE, uint32_t);
    QWEN_ALLOC(token_types, QWEN_VOCAB_SIZE, uint32_t);
    QWEN_ALLOC(token_hash_slots, QWEN_TOKEN_HASH_SIZE, uint32_t);
    QWEN_ALLOC(byte_tokens, 256u, uint32_t);
    QWEN_ALLOC(special_tokens, QWEN_SPECIAL_LIMIT, uint32_t);
    QWEN_ALLOC(merge_keys, QWEN_MERGE_HASH_SIZE, uint64_t);
    QWEN_ALLOC(merge_ranks, QWEN_MERGE_HASH_SIZE, uint32_t);
    QWEN_ALLOC(merge_outputs, QWEN_MERGE_HASH_SIZE, uint32_t);
    QWEN_ALLOC(token_buffer, QWEN_TOKEN_CAPACITY, uint32_t);
    QWEN_ALLOC(bpe_buffer, QWEN_MAX_PROMPT_BYTES, uint32_t);
#undef QWEN_ALLOC
    qwen_bytes_zero(runtime->token_hash_slots,
                    QWEN_TOKEN_HASH_SIZE * sizeof(uint32_t));
    qwen_bytes_zero(runtime->merge_keys,
                    QWEN_MERGE_HASH_SIZE * sizeof(uint64_t));
    qwen_bytes_zero(runtime->merge_ranks,
                    QWEN_MERGE_HASH_SIZE * sizeof(uint32_t));
    qwen_bytes_zero(runtime->merge_outputs,
                    QWEN_MERGE_HASH_SIZE * sizeof(uint32_t));
    runtime->token_capacity = QWEN_TOKEN_CAPACITY;
    return 1;
}

static void qwen_quant_dequantize(uint32_t type, const uint8_t *weights,
                                  uint32_t elements, float *output)
{
    uint32_t offset;

    for (offset = 0; offset < elements; offset += qwen_block_elements(type)) {
        uint32_t i;
        if (type == QWEN_GGML_F32) {
            for (i = 0; i < 1u; ++i) {
                output[offset + i] =
                    qwen_bits_float(qwen_u32(weights + i * 4u));
            }
            weights += 4u;
        } else if (type == QWEN_GGML_Q5_0) {
            float scale = qwen_half_float(qwen_u16(weights));
            const uint8_t *qh = weights + 2u;
            const uint8_t *qs = weights + 6u;
            for (i = 0; i < 32u; ++i) {
                uint8_t packed = qs[i & 15u];
                uint32_t low = (i < 16u) ? (packed & 15u) : (packed >> 4);
                uint32_t high = (qh[i >> 3] >> (i & 7u)) & 1u;
                output[offset + i] =
                    scale * ((float)(low | (high << 4)) - 16.0f);
            }
            weights += 22u;
        } else if (type == QWEN_GGML_Q8_0) {
            float scale = qwen_half_float(qwen_u16(weights));
            const int8_t *quant = (const int8_t *)(weights + 2u);
            for (i = 0; i < 32u; ++i) {
                output[offset + i] = scale * (float)quant[i];
            }
            weights += 34u;
        } else if (type == QWEN_GGML_Q4_K) {
            float d = qwen_half_float(qwen_u16(weights));
            float dmin = qwen_half_float(qwen_u16(weights + 2u));
            const uint8_t *scales = weights + 4u;
            const uint8_t *qs = weights + 16u;
            uint32_t group;
            for (group = 0; group < 8u; ++group) {
                uint32_t scale;
                uint32_t minimum;
                qwen_k4_scale_min(group, scales, &scale, &minimum);
                for (i = 0; i < 32u; ++i) {
                    uint8_t packed = qs[(group >> 1) * 32u + i];
                    uint32_t quant = (group & 1u) ?
                        (packed >> 4) : (packed & 15u);
                    output[offset + group * 32u + i] =
                        d * (float)scale * (float)quant -
                        dmin * (float)minimum;
                }
            }
            weights += 144u;
        } else {
            const uint8_t *ql = weights;
            const uint8_t *qh = weights + 128u;
            const int8_t *scales = (const int8_t *)(weights + 192u);
            float d = qwen_half_float(qwen_u16(weights + 208u));
            uint32_t base;
            for (base = 0; base < 256u; base += 128u) {
                uint32_t lane;
                for (lane = 0; lane < 32u; ++lane) {
                    uint8_t high = qh[lane];
                    uint32_t q0 = (ql[lane] & 15u) | ((high & 3u) << 4);
                    uint32_t q1 = (ql[lane + 32u] & 15u) |
                                  (((high >> 2) & 3u) << 4);
                    uint32_t q2 = (ql[lane] >> 4) |
                                  (((high >> 4) & 3u) << 4);
                    uint32_t q3 = (ql[lane + 32u] >> 4) |
                                  (((high >> 6) & 3u) << 4);
                    output[offset + base + lane] =
                        d * (float)scales[0] *
                        ((float)q0 - 32.0f);
                    output[offset + base + lane + 32u] =
                        d * (float)scales[2] *
                        ((float)q1 - 32.0f);
                    output[offset + base + lane + 64u] =
                        d * (float)scales[4] *
                        ((float)q2 - 32.0f);
                    output[offset + base + lane + 96u] =
                        d * (float)scales[6] *
                        ((float)q3 - 32.0f);
                }
                ql += 64u;
                qh += 32u;
                scales += 8u;
            }
            weights += 210u;
        }
    }
}

static uint32_t qwen_byte_class(uint8_t value)
{
    if (value == ' ' || value == '\t' || value == '\r' || value == '\n' ||
        value == '\v' || value == '\f') {
        return 0u;
    }
    if ((value >= 'a' && value <= 'z') || (value >= 'A' && value <= 'Z') ||
        value >= 0x80u) {
        return 1u;
    }
    if (value >= '0' && value <= '9') {
        return 2u;
    }
    return 3u;
}

static int qwen_contraction(const uint8_t *bytes, size_t length,
                            size_t position, size_t *end)
{
    static const char *const forms[] = {
        "'s", "'t", "'re", "'ve", "'m", "'ll", "'d"
    };
    uint32_t i;

    if (position >= length || bytes[position] != '\'') {
        return 0;
    }
    for (i = 0; i < 7u; ++i) {
        size_t j = 0u;
        while (forms[i][j] != '\0' && position + j < length &&
               bytes[position + j] == (uint8_t)forms[i][j]) {
            ++j;
        }
        if (forms[i][j] == '\0') {
            *end = position + j;
            return 1;
        }
    }
    return 0;
}

static int qwen_push_token(qwen_runtime_t *runtime, uint32_t *count,
                           uint32_t token)
{
    if (*count >= runtime->token_capacity) {
        return 0;
    }
    runtime->token_buffer[(*count)++] = token;
    return 1;
}

static int qwen_bpe_span(qwen_runtime_t *runtime, const uint8_t *bytes,
                         size_t length, uint32_t *token_count)
{
    size_t i;
    uint32_t count = 0u;

    for (i = 0; i < length; ++i) {
        uint32_t token = runtime->byte_tokens[bytes[i]];
        if (count >= QWEN_MAX_PROMPT_BYTES) {
            return 0;
        }
        runtime->bpe_buffer[count++] = token;
    }
    while (count > 1u) {
        uint32_t best_rank = UINT32_MAX;
        uint32_t best_index = UINT32_MAX;
        uint32_t best_output = 0u;
        uint32_t j;
        for (j = 0; j + 1u < count; ++j) {
            uint32_t merged;
            uint32_t rank = qwen_merge_rank(runtime, runtime->bpe_buffer[j],
                                             runtime->bpe_buffer[j + 1u],
                                             &merged);
            if (rank < best_rank) {
                best_rank = rank;
                best_index = j;
                best_output = merged;
            }
        }
        if (best_index == UINT32_MAX) {
            break;
        }
        runtime->bpe_buffer[best_index] = best_output;
        for (j = best_index + 1u; j + 1u < count; ++j) {
            runtime->bpe_buffer[j] = runtime->bpe_buffer[j + 1u];
        }
        --count;
    }
    for (i = 0; i < count; ++i) {
        if (!qwen_push_token(runtime, token_count, runtime->bpe_buffer[i])) {
            return 0;
        }
    }
    return 1;
}

static int qwen_encode_pretokens(qwen_runtime_t *runtime,
                                 const uint8_t *bytes, size_t length,
                                 uint32_t *token_count)
{
    size_t position = 0u;

    while (position < length) {
        size_t end;
        uint32_t cls;
        size_t start = position;

        if (qwen_contraction(bytes, length, position, &end)) {
            if (!qwen_bpe_span(runtime, bytes + position, end - position,
                               token_count)) {
                return 0;
            }
            position = end;
            continue;
        }
        if (bytes[position] == ' ' && position + 1u < length &&
            qwen_byte_class(bytes[position + 1u]) != 0u) {
            ++position;
        }
        cls = qwen_byte_class(bytes[position]);
        if (cls == 0u) {
            end = position + 1u;
            while (end < length && qwen_byte_class(bytes[end]) == 0u) {
                ++end;
            }
        } else if (cls == 2u) {
            end = position;
            while (end < length && qwen_byte_class(bytes[end]) == 2u &&
                   end - position < 3u) {
                ++end;
            }
        } else {
            end = position + 1u;
            while (end < length && qwen_byte_class(bytes[end]) == cls) {
                ++end;
            }
        }
        if (end <= position) {
            return 0;
        }
        if (!qwen_bpe_span(runtime, bytes + start, end - start, token_count)) {
            return 0;
        }
        position = end;
    }
    return 1;
}

static int qwen_push_text(qwen_runtime_t *runtime, const uint8_t *bytes,
                          size_t length, uint32_t *token_count)
{
    size_t start = 0u;
    size_t position = 0u;

    while (position < length) {
        uint32_t i;
        uint32_t matched = UINT32_MAX;
        size_t matched_length = 0u;
        for (i = 0; i < runtime->special_count; ++i) {
            uint32_t id = runtime->special_tokens[i];
            size_t token_length = runtime->token_lengths[id];
            size_t j;
            if (token_length == 0u || token_length > length - position) {
                continue;
            }
            for (j = 0; j < token_length; ++j) {
                if (runtime->token_data[id][j] != bytes[position + j]) {
                    break;
                }
            }
            if (j == token_length) {
                matched = id;
                matched_length = token_length;
                break;
            }
        }
        if (matched != UINT32_MAX) {
            if (position > start &&
                !qwen_encode_pretokens(runtime, bytes + start,
                                       position - start, token_count)) {
                return 0;
            }
            if (!qwen_push_token(runtime, token_count, matched)) {
                return 0;
            }
            position += matched_length;
            start = position;
        } else {
            ++position;
        }
    }
    return start == length ||
           qwen_encode_pretokens(runtime, bytes + start, length - start,
                                 token_count);
}

static float qwen_rsqrt(float value)
{
    uint32_t bits;
    float result;
    uint32_t iteration;

    if (value <= 0.0f) {
        return 0.0f;
    }
    bits = qwen_float_bits(value);
    bits = 0x5f375a86u - (bits >> 1);
    result = qwen_bits_float(bits);
    for (iteration = 0; iteration < 4u; ++iteration) {
        result *= 1.5f - 0.5f * value * result * result;
    }
    return result;
}

static float qwen_exp(float value)
{
    const float ln2 = 0.6931471805599453f;
    int32_t exponent;
    float remainder;
    float term = 1.0f;
    float sum = 1.0f;
    uint32_t i;

    if (value < -80.0f) {
        return 0.0f;
    }
    if (value > 80.0f) {
        value = 80.0f;
    }
    exponent = (int32_t)(value / ln2);
    if ((float)exponent * ln2 > value) {
        --exponent;
    }
    remainder = value - (float)exponent * ln2;
    for (i = 1u; i <= 10u; ++i) {
        term *= remainder / (float)i;
        sum += term;
    }
    if (exponent > 60) {
        return sum * 1.152921504606846976e18f;
    }
    if (exponent < -60) {
        return 0.0f;
    }
    if (exponent >= 0) {
        while (exponent-- > 0) {
            sum *= 2.0f;
        }
    } else {
        while (exponent++ < 0) {
            sum *= 0.5f;
        }
    }
    return sum;
}

static float qwen_sin(float value)
{
    float x = value;
    float square;
    while (x > QWEN_PI) {
        x -= QWEN_TAU;
    }
    while (x < -QWEN_PI) {
        x += QWEN_TAU;
    }
    square = x * x;
    return x * (1.0f - square / 6.0f + square * square / 120.0f -
                square * square * square / 5040.0f +
                square * square * square * square / 362880.0f);
}

static float qwen_cos(float value)
{
    float x = value;
    float square;
    while (x > QWEN_PI) {
        x -= QWEN_TAU;
    }
    while (x < -QWEN_PI) {
        x += QWEN_TAU;
    }
    square = x * x;
    return 1.0f - square / 2.0f + square * square / 24.0f -
           square * square * square / 720.0f +
           square * square * square * square / 40320.0f;
}

static uint64_t qwen_read_tsc(void)
{
    uint32_t low;
    uint32_t high;
    __asm__ volatile("lfence; rdtsc; lfence"
                     : "=a"(low), "=d"(high) : : "memory");
    return ((uint64_t)high << 32) | low;
}

static void qwen_zero_floats(float *values, uint32_t count)
{
    uint32_t i;
    for (i = 0; i < count; ++i) {
        values[i] = 0.0f;
    }
}

static float qwen_f32_at(const uint8_t *data, uint32_t index)
{
    return qwen_bits_float(qwen_u32(data + (size_t)index * 4u));
}

static int qwen_tensor_row_dot(const qwen_tensor_t *tensor, uint32_t row,
                               const float *input, float *result)
{
    uint32_t rows = (uint32_t)tensor->dims[1];
    uint32_t columns = (uint32_t)tensor->dims[0];
    size_t row_bytes;

    if (rows == 0u || row >= rows) {
        return 0;
    }
    row_bytes = tensor->bytes / rows;
    return qwen_quant_dot(tensor->type, tensor->data + row_bytes * row,
                          input, columns, result) == LLM_OK;
}

static int qwen_matvec(const qwen_tensor_t *tensor, const float *input,
                       float *output)
{
    uint32_t row;
    uint32_t rows = (uint32_t)tensor->dims[1];

    for (row = 0; row < rows; ++row) {
        if (!qwen_tensor_row_dot(tensor, row, input, output + row)) {
            return 0;
        }
    }
    return 1;
}

static void qwen_rms_norm(const float *input, const uint8_t *weights,
                          float *output, uint32_t dimension)
{
    float square_sum = 0.0f;
    float factor;
    uint32_t i;

    for (i = 0; i < dimension; ++i) {
        square_sum += input[i] * input[i];
    }
    factor = qwen_rsqrt(square_sum / (float)dimension + 0.000001f);
    for (i = 0; i < dimension; ++i) {
        output[i] = input[i] * factor * qwen_f32_at(weights, i);
    }
}

static void qwen_rope(float *values, uint32_t heads, uint32_t position)
{
    uint32_t head;
    float frequency = 1.0f;
    const float ratio = 0.6493816315762113f;

    for (head = 0; head < heads; ++head) {
        uint32_t pair;
        frequency = 1.0f;
        for (pair = 0; pair < QWEN_HEAD_SIZE / 2u; ++pair) {
            uint32_t index = head * QWEN_HEAD_SIZE + pair * 2u;
            float angle = (float)position * frequency;
            float cosine = qwen_cos(angle);
            float sine = qwen_sin(angle);
            float first = values[index];
            float second = values[index + 1u];
            values[index] = first * cosine - second * sine;
            values[index + 1u] = first * sine + second * cosine;
            frequency *= ratio;
        }
    }
}

static int qwen_forward(qwen_runtime_t *runtime, uint32_t token,
                        uint32_t position)
{
    uint32_t layer_index;
    size_t embedding_row_bytes =
        runtime->embedding.bytes / QWEN_VOCAB_SIZE;
    const uint8_t *embedding_row =
        runtime->embedding.data + embedding_row_bytes * token;

    qwen_quant_dequantize(runtime->embedding.type, embedding_row, QWEN_DIM,
                          runtime->x);
    for (layer_index = 0; layer_index < QWEN_LAYERS; ++layer_index) {
        qwen_layer_t *layer = &runtime->layers[layer_index];
        uint32_t i;
        float *layer_keys =
            runtime->key_cache +
            (size_t)layer_index * runtime->context_capacity * QWEN_KV_DIM;
        float *layer_values =
            runtime->value_cache +
            (size_t)layer_index * runtime->context_capacity * QWEN_KV_DIM;

        qwen_rms_norm(runtime->x, layer->attn_norm.data, runtime->norm,
                      QWEN_DIM);
        if (!qwen_matvec(&layer->q_weight, runtime->norm, runtime->q) ||
            !qwen_matvec(&layer->k_weight, runtime->norm, runtime->k) ||
            !qwen_matvec(&layer->v_weight, runtime->norm, runtime->v)) {
            return 0;
        }
        for (i = 0; i < QWEN_DIM; ++i) {
            runtime->q[i] += qwen_f32_at(layer->q_bias.data, i);
        }
        for (i = 0; i < QWEN_KV_DIM; ++i) {
            runtime->k[i] += qwen_f32_at(layer->k_bias.data, i);
            runtime->v[i] += qwen_f32_at(layer->v_bias.data, i);
        }
        qwen_rope(runtime->q, QWEN_HEADS, position);
        qwen_rope(runtime->k, QWEN_KV_HEADS, position);
        qwen_bytes_copy((uint8_t *)(layer_keys + (size_t)position *
                                   QWEN_KV_DIM),
                        (const uint8_t *)runtime->k,
                        QWEN_KV_DIM * sizeof(float));
        qwen_bytes_copy((uint8_t *)(layer_values + (size_t)position *
                                   QWEN_KV_DIM),
                        (const uint8_t *)runtime->v,
                        QWEN_KV_DIM * sizeof(float));
        qwen_zero_floats(runtime->attention, QWEN_DIM);
        for (i = 0; i < QWEN_HEADS; ++i) {
            uint32_t kv_head = i / (QWEN_HEADS / QWEN_KV_HEADS);
            uint32_t q_offset = i * QWEN_HEAD_SIZE;
            uint32_t kv_offset = kv_head * QWEN_HEAD_SIZE;
            uint32_t cache_position;
            float maximum = -3.402823466e+38f;
            float denominator = 0.0f;

            for (cache_position = 0; cache_position <= position;
                 ++cache_position) {
                const float *key =
                    layer_keys + (size_t)cache_position * QWEN_KV_DIM +
                    kv_offset;
                float score = 0.0f;
                uint32_t d;
                for (d = 0; d < QWEN_HEAD_SIZE; ++d) {
                    score += runtime->q[q_offset + d] * key[d];
                }
                score *= QWEN_SQRT_HEAD;
                runtime->attention_scores[cache_position] = score;
                if (score > maximum) {
                    maximum = score;
                }
            }
            for (cache_position = 0; cache_position <= position;
                 ++cache_position) {
                float weight = qwen_exp(runtime->attention_scores[
                    cache_position] - maximum);
                runtime->attention_scores[cache_position] = weight;
                denominator += weight;
            }
            if (denominator > 0.0f) {
                float inverse = 1.0f / denominator;
                uint32_t d;
                for (d = 0; d < QWEN_HEAD_SIZE; ++d) {
                    float weighted = 0.0f;
                    for (cache_position = 0; cache_position <= position;
                         ++cache_position) {
                        const float *value =
                            layer_values +
                            (size_t)cache_position * QWEN_KV_DIM + kv_offset;
                        weighted += runtime->attention_scores[cache_position] *
                                    value[d];
                    }
                    runtime->attention[q_offset + d] = weighted * inverse;
                }
            }
        }
        if (!qwen_matvec(&layer->attn_output, runtime->attention,
                         runtime->next)) {
            return 0;
        }
        for (i = 0; i < QWEN_DIM; ++i) {
            runtime->x[i] += runtime->next[i];
        }
        qwen_rms_norm(runtime->x, layer->ffn_norm.data, runtime->norm,
                      QWEN_DIM);
        if (!qwen_matvec(&layer->ffn_gate, runtime->norm,
                         runtime->ffn_gate) ||
            !qwen_matvec(&layer->ffn_up, runtime->norm, runtime->ffn_up)) {
            return 0;
        }
        for (i = 0; i < QWEN_FFN; ++i) {
            float gate = runtime->ffn_gate[i];
            runtime->ffn_gate[i] =
                (gate / (1.0f + qwen_exp(-gate))) * runtime->ffn_up[i];
        }
        if (!qwen_matvec(&layer->ffn_down, runtime->ffn_gate,
                         runtime->next)) {
            return 0;
        }
        for (i = 0; i < QWEN_DIM; ++i) {
            runtime->x[i] += runtime->next[i];
        }
    }
    qwen_rms_norm(runtime->x, runtime->output_norm.data, runtime->norm,
                  QWEN_DIM);
    {
        uint32_t row;
        for (row = 0; row < QWEN_VOCAB_SIZE; ++row) {
            if (!qwen_tensor_row_dot(&runtime->embedding, row, runtime->norm,
                                     runtime->logits + row)) {
                return 0;
            }
        }
    }
    return 1;
}

static uint32_t qwen_argmax(const float *values, uint32_t count)
{
    uint32_t best = 0u;
    uint32_t i;
    for (i = 1u; i < count; ++i) {
        if (values[i] > values[best]) {
            best = i;
        }
    }
    return best;
}

static uint32_t qwen_decode_codepoint(uint32_t codepoint, uint8_t *output,
                                      uint32_t capacity, uint32_t used)
{
    uint32_t byte;
    for (byte = 0; byte < 256u; ++byte) {
        if (qwen_byte_codepoint(byte) == codepoint) {
            if (used >= capacity) {
                return UINT32_MAX;
            }
            output[used] = (uint8_t)byte;
            return used + 1u;
        }
    }
    return UINT32_MAX;
}

static uint32_t qwen_decode_token(const qwen_runtime_t *runtime,
                                  uint32_t token, uint8_t *output,
                                  uint32_t capacity)
{
    const uint8_t *encoded = runtime->token_data[token];
    uint32_t length = runtime->token_lengths[token];
    uint32_t position = 0u;
    uint32_t used = 0u;

    if (runtime->token_types[token] == 3u ||
        runtime->token_types[token] == 4u) {
        if (length > capacity) {
            return UINT32_MAX;
        }
        qwen_bytes_copy(output, encoded, length);
        return length;
    }
    while (position < length) {
        uint32_t codepoint;
        uint32_t expected;
        uint8_t first = encoded[position++];
        if (first < 0x80u) {
            codepoint = first;
            expected = 0u;
        } else if ((first & 0xe0u) == 0xc0u) {
            codepoint = first & 0x1fu;
            expected = 1u;
        } else if ((first & 0xf0u) == 0xe0u) {
            codepoint = first & 0x0fu;
            expected = 2u;
        } else if ((first & 0xf8u) == 0xf0u) {
            codepoint = first & 0x07u;
            expected = 3u;
        } else {
            return UINT32_MAX;
        }
        if (position + expected > length) {
            return UINT32_MAX;
        }
        while (expected-- > 0u) {
            uint8_t continuation = encoded[position++];
            if ((continuation & 0xc0u) != 0x80u) {
                return UINT32_MAX;
            }
            codepoint = (codepoint << 6) | (continuation & 0x3fu);
        }
        used = qwen_decode_codepoint(codepoint, output, capacity, used);
        if (used == UINT32_MAX) {
            return UINT32_MAX;
        }
    }
    return used;
}

static int qwen_allocate_generation(qwen_runtime_t *runtime,
                                    uint32_t context_capacity)
{
    size_t cache_floats =
        (size_t)QWEN_LAYERS * context_capacity * QWEN_KV_DIM;

    runtime->context_capacity = context_capacity;
#define QWEN_GEN_ALLOC(field, count)                                          \
    do {                                                                     \
        runtime->field = (float *)qwen_arena_alloc(                          \
            runtime, (size_t)(count) * sizeof(float));                      \
        if (!runtime->field) {                                               \
            return 0;                                                        \
        }                                                                    \
    } while (0)
    QWEN_GEN_ALLOC(x, QWEN_DIM);
    QWEN_GEN_ALLOC(next, QWEN_DIM);
    QWEN_GEN_ALLOC(norm, QWEN_DIM);
    QWEN_GEN_ALLOC(q, QWEN_DIM);
    QWEN_GEN_ALLOC(k, QWEN_KV_DIM);
    QWEN_GEN_ALLOC(v, QWEN_KV_DIM);
    QWEN_GEN_ALLOC(attention, QWEN_DIM);
    QWEN_GEN_ALLOC(attention_scores, context_capacity);
    QWEN_GEN_ALLOC(ffn_gate, QWEN_FFN);
    QWEN_GEN_ALLOC(ffn_up, QWEN_FFN);
    QWEN_GEN_ALLOC(logits, QWEN_VOCAB_SIZE);
    QWEN_GEN_ALLOC(key_cache, cache_floats);
    QWEN_GEN_ALLOC(value_cache, cache_floats);
#undef QWEN_GEN_ALLOC
    return 1;
}

llm_status_t qwen_generate(qwen_runtime_t *runtime, const char *prompt,
                           size_t prompt_bytes, uint32_t max_tokens,
                           llm_token_callback_t callback, void *context)
{
    static const uint8_t prefix[] =
        "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. "
        "You are a helpful assistant.<|im_end|>\n<|im_start|>user\n";
    static const uint8_t suffix[] =
        "<|im_end|>\n<|im_start|>assistant\n";
    uint64_t start;
    uint64_t tokenization_start;
    uint32_t prompt_tokens = 0u;
    uint32_t position;
    uint32_t generated = 0u;
    uint32_t context_capacity;
    llm_status_t status = LLM_OK;

    if (!runtime || !callback || (!prompt && prompt_bytes != 0u)) {
        return LLM_ERR_ARGUMENT;
    }
    if (!runtime->initialized) {
        return LLM_ERR_NOT_INITIALIZED;
    }
    if (prompt_bytes > QWEN_MAX_PROMPT_BYTES) {
        return LLM_ERR_PROMPT_TOO_LONG;
    }
    if (max_tokens == 0u || max_tokens > QWEN_MAX_GENERATED_TOKENS) {
        return LLM_ERR_OUTPUT_LIMIT;
    }
    start = qwen_read_tsc();
    tokenization_start = start;
    qwen_bytes_zero(&runtime->metrics, sizeof(runtime->metrics));
    runtime->cancel_requested = 0u;
    if (!qwen_push_text(runtime, prefix, sizeof(prefix) - 1u,
                        &prompt_tokens) ||
        (prompt_bytes != 0u &&
         !qwen_push_text(runtime, (const uint8_t *)prompt, prompt_bytes,
                         &prompt_tokens)) ||
        !qwen_push_text(runtime, suffix, sizeof(suffix) - 1u,
                        &prompt_tokens)) {
        runtime->metrics.stop_reason = LLM_STOP_ERROR;
        return LLM_ERR_PROMPT_ENCODING;
    }
    runtime->metrics.tokenization_cycles =
        qwen_read_tsc() - tokenization_start;
    runtime->metrics.prompt_tokens = prompt_tokens;
    if (prompt_tokens == 0u || prompt_tokens > QWEN_CONTEXT_SIZE) {
        return LLM_ERR_CONTEXT_LIMIT;
    }
    context_capacity = prompt_tokens + max_tokens - 1u;
    if (context_capacity > QWEN_CONTEXT_SIZE) {
        context_capacity = QWEN_CONTEXT_SIZE;
    }
    runtime->arena_used = runtime->persistent_used;
    if (!qwen_allocate_generation(runtime, context_capacity)) {
        runtime->arena_used = runtime->persistent_used;
        runtime->metrics.stop_reason = LLM_STOP_ERROR;
        runtime->metrics.arena_capacity = runtime->arena_capacity;
        runtime->metrics.arena_used = runtime->persistent_used;
        runtime->metrics.arena_peak = runtime->arena_peak;
        return LLM_ERR_ARENA_SIZE;
    }
    runtime->metrics.arena_capacity = runtime->arena_capacity;
    runtime->metrics.context_position = 0u;
    for (position = 0; position < prompt_tokens; ++position) {
        uint64_t prefill_start = qwen_read_tsc();
        if (runtime->cancel_requested) {
            runtime->metrics.stop_reason = LLM_STOP_CANCELLED;
            runtime->metrics.context_position = position;
            runtime->metrics.arena_used = runtime->arena_used;
            runtime->metrics.arena_peak = runtime->arena_peak;
            return LLM_OK;
        }
        if (!qwen_forward(runtime, runtime->token_buffer[position], position)) {
            runtime->metrics.stop_reason = LLM_STOP_ERROR;
            return LLM_ERR_MODEL_FORMAT;
        }
        runtime->metrics.prefill_cycles += qwen_read_tsc() - prefill_start;
    }
    runtime->metrics.context_position = prompt_tokens - 1u;
    position = prompt_tokens;
    while (generated < max_tokens) {
        uint64_t token_start = qwen_read_tsc();
        uint32_t token = qwen_argmax(runtime->logits, QWEN_VOCAB_SIZE);
        uint8_t decoded[4096];
        uint32_t decoded_length;

        if (runtime->cancel_requested) {
            runtime->metrics.stop_reason = LLM_STOP_CANCELLED;
            break;
        }
        if (token == QWEN_EOS) {
            runtime->metrics.stop_reason = LLM_STOP_EOS;
            break;
        }
        decoded_length = qwen_decode_token(runtime, token, decoded,
                                           sizeof(decoded));
        if (decoded_length == UINT32_MAX ||
            callback(decoded, decoded_length, generated, context) != 0) {
            runtime->metrics.stop_reason = LLM_STOP_ERROR;
            runtime->metrics.generated_tokens = generated;
            runtime->metrics.last_token_cycles =
                qwen_read_tsc() - token_start;
            runtime->metrics.generation_cycles = qwen_read_tsc() - start;
            return LLM_ERR_CALLBACK;
        }
        ++generated;
        runtime->metrics.last_token_cycles = qwen_read_tsc() - token_start;
        if (generated >= max_tokens) {
            runtime->metrics.stop_reason = LLM_STOP_LIMIT;
            break;
        }
        if (position >= context_capacity) {
            runtime->metrics.stop_reason = LLM_STOP_CONTEXT;
            break;
        }
        if (!qwen_forward(runtime, token, position)) {
            runtime->metrics.stop_reason = LLM_STOP_ERROR;
            return LLM_ERR_MODEL_FORMAT;
        }
        runtime->metrics.generation_cycles +=
            qwen_read_tsc() - token_start;
        runtime->metrics.context_position = position;
        ++position;
    }
    if (runtime->metrics.stop_reason == LLM_STOP_LIMIT &&
        generated < max_tokens) {
        runtime->metrics.stop_reason = LLM_STOP_CONTEXT;
    }
    runtime->metrics.generated_tokens = generated;
    runtime->metrics.generation_cycles += qwen_read_tsc() - start;
    runtime->metrics.arena_used = runtime->arena_used;
    runtime->metrics.arena_peak = runtime->arena_peak;
    return status;
}

llm_status_t qwen_get_metrics(const qwen_runtime_t *runtime,
                              llm_metrics_t *metrics)
{
    if (!runtime || !metrics) {
        return LLM_ERR_ARGUMENT;
    }
    if (!runtime->initialized) {
        return LLM_ERR_NOT_INITIALIZED;
    }
    *metrics = runtime->metrics;
    return LLM_OK;
}

void qwen_request_cancel(qwen_runtime_t *runtime)
{
    if (runtime && runtime->initialized) {
        runtime->cancel_requested = 1u;
    }
}

const char *qwen_status_string(llm_status_t status)
{
    switch (status) {
    case LLM_OK: return "ok";
    case LLM_ERR_ARGUMENT: return "invalid argument";
    case LLM_ERR_MODEL_SIZE: return "invalid model size";
    case LLM_ERR_MODEL_FORMAT: return "malformed or unsupported model data";
    case LLM_ERR_MODEL_VERSION: return "unsupported model version";
    case LLM_ERR_TOKENIZER_SIZE: return "invalid tokenizer size";
    case LLM_ERR_TOKENIZER_FORMAT: return "malformed tokenizer";
    case LLM_ERR_TOKENIZER_VERSION: return "unsupported tokenizer version";
    case LLM_ERR_ARENA_NULL: return "arena is null";
    case LLM_ERR_ARENA_SIZE: return "arena is too small";
    case LLM_ERR_ARENA_EXHAUSTED: return "arena exhausted";
    case LLM_ERR_PROMPT_TOO_LONG: return "prompt exceeds Qwen limit";
    case LLM_ERR_OUTPUT_LIMIT: return "output exceeds Qwen limit";
    case LLM_ERR_CALLBACK: return "token callback failed";
    case LLM_ERR_NOT_INITIALIZED: return "runtime is not initialized";
    case LLM_ERR_PROMPT_ENCODING: return "prompt tokenization failed";
    case LLM_ERR_CONTEXT_LIMIT: return "context limit exceeded";
    case LLM_ERR_MODEL_UNSUPPORTED: return "unsupported GGUF/model";
    default: return "unknown Qwen runtime status";
    }
}

const char *qwen_runtime_name(void)
{
    return "Qwen2.5-0.5B-Instruct GGUF v3";
}

llm_status_t qwen_runtime_init(qwen_runtime_t *runtime,
                               const void *model_blob, size_t model_bytes,
                               void *arena, size_t arena_bytes)
{
    const uint8_t *blob = (const uint8_t *)model_blob;
    qwen_reader_t reader;
    qwen_metadata_t metadata;
    uint32_t version;
    int metadata_result;
    int tensors_result;

    if (!runtime || !model_blob) {
        return LLM_ERR_ARGUMENT;
    }
    if (model_bytes < 24u) {
        return LLM_ERR_MODEL_FORMAT;
    }
    qwen_bytes_zero(runtime, sizeof(*runtime));
    if (blob[0] != 'G' || blob[1] != 'G' || blob[2] != 'U' ||
        blob[3] != 'F') {
        return LLM_ERR_MODEL_FORMAT;
    }
    version = qwen_u32(blob + 4u);
    if (version != QWEN_GGUF_VERSION) {
        return LLM_ERR_MODEL_UNSUPPORTED;
    }
    qwen_bytes_zero(&metadata, sizeof(metadata));
    metadata.tensors = qwen_u64(blob + 8u);
    metadata.metadata = qwen_u64(blob + 16u);
    if (metadata.tensors != 290u || metadata.metadata > 4096u) {
        return LLM_ERR_MODEL_UNSUPPORTED;
    }
    if (!arena) {
        return LLM_ERR_ARENA_NULL;
    }
    if (arena_bytes < QWEN_ARENA_MIN_BYTES) {
        return LLM_ERR_ARENA_SIZE;
    }
    runtime->model_blob = blob;
    runtime->model_bytes = model_bytes;
    runtime->arena = (uint8_t *)arena;
    runtime->arena_capacity = arena_bytes;
    if (!qwen_runtime_storage_init(runtime)) {
        return LLM_ERR_ARENA_SIZE;
    }
    reader.bytes = blob;
    reader.length = model_bytes;
    reader.position = 24u;
    reader.failed = 0;
    metadata_result = qwen_metadata_parse(runtime, &reader, &metadata);
    if (metadata_result < 0) {
        return LLM_ERR_MODEL_UNSUPPORTED;
    }
    if (metadata_result == 0) {
        return LLM_ERR_MODEL_FORMAT;
    }
    runtime->vocab_size = metadata.vocab;
    tensors_result = qwen_parse_tensors(runtime, &reader, metadata.tensors,
                                        metadata.alignment);
    if (!tensors_result) {
        return LLM_ERR_MODEL_FORMAT;
    }
    if (!qwen_tokenizer_build(runtime, &metadata, blob)) {
        return LLM_ERR_TOKENIZER_FORMAT;
    }
    runtime->persistent_used = runtime->arena_used;
    runtime->initialized = 1u;
    runtime->metrics.arena_capacity = runtime->arena_capacity;
    runtime->metrics.arena_used = runtime->arena_used;
    runtime->metrics.arena_peak = runtime->arena_peak;
    runtime->metrics.stop_reason = LLM_STOP_LIMIT;
    return LLM_OK;
}
