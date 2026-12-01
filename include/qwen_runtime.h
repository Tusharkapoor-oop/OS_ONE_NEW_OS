#ifndef QWEN_RUNTIME_H
#define QWEN_RUNTIME_H

#include "llm_runtime.h"

#define QWEN_GGUF_VERSION 3u
#define QWEN_VOCAB_SIZE 151936u
#define QWEN_CONTEXT_SIZE 32768u
#define QWEN_MAX_PROMPT_BYTES 4096u
#define QWEN_MAX_GENERATED_TOKENS 128u
#define QWEN_RUNTIME_ARENA_BYTES (32u * 1024u * 1024u)
#define QWEN_ARENA_MIN_BYTES (12u * 1024u * 1024u)
#define QWEN_FULL_CONTEXT_CACHE_BYTES (768u * 1024u * 1024u)

typedef enum {
    QWEN_GGML_F32 = 0,
    QWEN_GGML_Q5_0 = 6,
    QWEN_GGML_Q8_0 = 8,
    QWEN_GGML_Q4_K = 12,
    QWEN_GGML_Q6_K = 14
} qwen_ggml_type_t;

typedef struct {
    const uint8_t *data;
    size_t bytes;
    uint64_t elements;
    uint64_t dims[2];
    uint32_t dimensions;
    uint32_t type;
} qwen_tensor_t;

typedef struct {
    qwen_tensor_t attn_norm;
    qwen_tensor_t q_weight;
    qwen_tensor_t q_bias;
    qwen_tensor_t k_weight;
    qwen_tensor_t k_bias;
    qwen_tensor_t v_weight;
    qwen_tensor_t v_bias;
    qwen_tensor_t attn_output;
    qwen_tensor_t ffn_norm;
    qwen_tensor_t ffn_gate;
    qwen_tensor_t ffn_up;
    qwen_tensor_t ffn_down;
} qwen_layer_t;

typedef struct qwen_runtime {
    const uint8_t *model_blob;
    size_t model_bytes;
    uint8_t *arena;
    size_t arena_capacity;
    size_t arena_used;
    size_t arena_peak;
    size_t persistent_used;

    qwen_tensor_t embedding;
    qwen_tensor_t output_norm;
    qwen_layer_t layers[24];

    const uint8_t **token_data;
    uint32_t *token_lengths;
    uint32_t *token_types;
    uint32_t *token_hash_slots;
    uint32_t *byte_tokens;
    uint32_t *special_tokens;
    uint32_t special_count;
    uint64_t *merge_keys;
    uint32_t *merge_ranks;
    uint32_t *merge_outputs;
    uint32_t *token_buffer;
    uint32_t *bpe_buffer;
    uint32_t vocab_size;
    uint32_t merge_capacity;
    uint32_t token_capacity;
    uint32_t context_capacity;

    float *x;
    float *next;
    float *norm;
    float *q;
    float *k;
    float *v;
    float *attention;
    float *attention_scores;
    float *ffn_gate;
    float *ffn_up;
    float *logits;
    float *key_cache;
    float *value_cache;

    uint32_t initialized;
    uint32_t cancel_requested;
    llm_metrics_t metrics;
} qwen_runtime_t;

/*
 * This backend accepts only the Qwen2.5-0.5B-Instruct GGUF v3 layout
 * (Qwen2, 896/4864, 24 layers, 14 Q heads, 2 KV heads, vocab 151936,
 * context 32768, tied embeddings) and GGML types F32/Q5_0/Q8_0/Q4_K/Q6_K.
 * The blob is borrowed and must remain mapped and unchanged for the runtime's
 * lifetime. The arena is caller-owned. QWEN_RUNTIME_ARENA_BYTES provides
 * tokenizer, activation, and KV storage for the 512-token target context;
 * QWEN_FULL_CONTEXT_CACHE_BYTES is only the KV cache for all 32768 tokens.
 * Full-context generation needs additional tokenizer and activation storage.
 * Smaller arenas can serve shorter prompts/generations, but generation
 * returns LLM_ERR_ARENA_SIZE when its requested cache will not fit.
 *
 * Tokenization uses the GGUF GPT-2 byte alphabet and merge ranks. Its
 * Qwen2-specific pre-token boundary handling is intentionally documented as
 * best-effort; tokenizer parity has not been certified against Transformers.
 * Generation is greedy, includes the fixed Qwen system/user chat template,
 * does not add BOS, and stops on token 151645. No libc, filesystem, or OS
 * services are used by the backend.
 */
llm_status_t qwen_runtime_init(qwen_runtime_t *runtime,
                               const void *model_blob, size_t model_bytes,
                               void *arena, size_t arena_bytes);
llm_status_t qwen_generate(qwen_runtime_t *runtime, const char *prompt,
                           size_t prompt_bytes, uint32_t max_tokens,
                           llm_token_callback_t callback, void *context);
llm_status_t qwen_get_metrics(const qwen_runtime_t *runtime,
                              llm_metrics_t *metrics);
void qwen_request_cancel(qwen_runtime_t *runtime);
const char *qwen_status_string(llm_status_t status);
const char *qwen_runtime_name(void);

/* Quantized row-dot primitive shared by the runtime and focused host tests. */
llm_status_t qwen_quant_dot(uint32_t ggml_type, const void *weights,
                            const float *input, uint32_t elements,
                            float *result);

#endif
