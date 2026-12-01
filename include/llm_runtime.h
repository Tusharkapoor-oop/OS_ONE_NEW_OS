#ifndef LLM_RUNTIME_H
#define LLM_RUNTIME_H

#include <stddef.h>
#include <stdint.h>

#define LLM_MODEL_MAGIC 0x314D4C4Cu
#define LLM_TOKENIZER_MAGIC 0x315A544Bu
#define LLM_FORMAT_VERSION 1u
#define LLM_CONTEXT_LIMIT 512u
#define LLM_OUTPUT_LIMIT 128u
#define LLM_PROMPT_BYTE_LIMIT 2048u
#define LLM_RUNTIME_ARENA_BYTES (8u * 1024u * 1024u)

typedef enum {
    LLM_OK = 0,
    LLM_ERR_ARGUMENT,
    LLM_ERR_MODEL_SIZE,
    LLM_ERR_MODEL_FORMAT,
    LLM_ERR_MODEL_VERSION,
    LLM_ERR_TOKENIZER_SIZE,
    LLM_ERR_TOKENIZER_FORMAT,
    LLM_ERR_TOKENIZER_VERSION,
    LLM_ERR_ARENA_NULL,
    LLM_ERR_ARENA_SIZE,
    LLM_ERR_ARENA_EXHAUSTED,
    LLM_ERR_PROMPT_TOO_LONG,
    LLM_ERR_OUTPUT_LIMIT,
    LLM_ERR_CALLBACK,
    LLM_ERR_NOT_INITIALIZED,
    LLM_ERR_PROMPT_ENCODING,
    LLM_ERR_CONTEXT_LIMIT,
    LLM_ERR_MODEL_UNSUPPORTED
} llm_status_t;

typedef enum {
    LLM_STOP_LIMIT = 0,
    LLM_STOP_EOS,
    LLM_STOP_CONTEXT,
    LLM_STOP_CANCELLED,
    LLM_STOP_ERROR
} llm_stop_reason_t;

typedef int (*llm_token_callback_t)(const uint8_t *bytes, size_t length,
                                    uint32_t token_index, void *context);

struct qwen_runtime;

typedef enum {
    LLM_MATVEC_SCALAR = 0,
    LLM_MATVEC_AVX2_FMA = 1
} llm_matvec_kernel_t;

void llm_matvec_avx2(float *output, const float *weights, const float *input,
                     uint32_t rows, uint32_t columns);

typedef struct {
    size_t arena_capacity;
    size_t arena_used;
    size_t arena_peak;
    uint32_t prompt_tokens;
    uint32_t generated_tokens;
    llm_stop_reason_t stop_reason;
    uint32_t context_position;
    uint64_t validation_cycles;
    uint64_t tokenization_cycles;
    uint64_t prefill_cycles;
    uint64_t generation_cycles;
    uint64_t last_token_cycles;
} llm_metrics_t;

typedef struct {
    uint32_t dim;
    uint32_t hidden_dim;
    uint32_t layers;
    uint32_t heads;
    uint32_t kv_heads;
    uint32_t vocab_size;
    uint32_t context_length;
    uint32_t shared_classifier;
    uint32_t kv_dim;
    const float *embedding;
    const float *rms_att;
    const float *wq;
    const float *wk;
    const float *wv;
    const float *wo;
    const float *rms_ffn;
    const float *w1;
    const float *w2;
    const float *w3;
    const float *rms_final;
    const float *classifier;
} llm_model_t;

typedef struct {
    uint32_t vocab_size;
    uint32_t max_token_length;
    const uint8_t **token_data;
    uint32_t *token_lengths;
    float *scores;
    uint32_t *sorted_ids;
    uint32_t bos_token;
    uint32_t eos_token;
} llm_tokenizer_t;

typedef struct {
    llm_model_t model;
    llm_tokenizer_t tokenizer;
    uint8_t *arena;
    size_t arena_capacity;
    size_t arena_used;
    size_t arena_peak;
    uint32_t *token_ids;
    float *x;
    float *next;
    float *norm;
    float *q;
    float *k;
    float *v;
    float *att;
    float *ffn_hidden;
    float *ffn_gate;
    float *logits;
    float *key_cache;
    float *value_cache;
    uint32_t cancel_requested;
    llm_matvec_kernel_t matvec_kernel;

    /* Matvec dispatch evidence. The AVX2/FMA path is only selected after the
     * CPU reports support, so these counters record what was eligible,
     * validated, measured, and ultimately banned. */
    uint32_t matvec_ready;
    uint32_t matvec_calls;
    uint64_t matvec_ticks;
    uint32_t matvec_eligible_mask;
    uint32_t matvec_validated_mask;
    uint32_t matvec_measured_mask;
    uint32_t matvec_banned_mask;
    uint64_t matvec_ticks_by_kernel[2];

    llm_metrics_t metrics;
    struct qwen_runtime *qwen_backend;
} llm_runtime_t;

llm_status_t llm_runtime_init(llm_runtime_t *runtime, void *arena,
                              size_t arena_bytes, const void *model,
                              size_t model_bytes, const void *tokenizer,
                              size_t tokenizer_bytes);

llm_status_t llm_generate(llm_runtime_t *runtime, const char *prompt,
                          size_t prompt_bytes, uint32_t max_tokens,
                          llm_token_callback_t callback, void *context);

llm_status_t llm_set_matvec_kernel(llm_runtime_t *runtime,
                                   llm_matvec_kernel_t kernel);
const char *llm_matvec_kernel_name(llm_matvec_kernel_t kernel);

llm_status_t llm_get_metrics(const llm_runtime_t *runtime,
                             llm_metrics_t *metrics);
void llm_request_cancel(llm_runtime_t *runtime);

/* Deterministic primitives used by generation and by source-bound golden tests. */
llm_status_t llm_tokenize(const llm_runtime_t *runtime, const char *prompt,
                          size_t bytes, uint32_t *tokens, uint32_t capacity,
                          uint32_t *count);
llm_status_t llm_step(llm_runtime_t *runtime, uint32_t token, uint32_t position);
uint32_t llm_argmax(const float *values, uint32_t count);
uint32_t llm_decode_token(const llm_runtime_t *runtime, uint32_t previous,
                          uint32_t token, uint8_t *output, uint32_t capacity);

const char *llm_status_string(llm_status_t status);
const char *llm_stop_reason_string(llm_stop_reason_t reason);
const char *llm_runtime_name(const llm_runtime_t *runtime);

#endif
