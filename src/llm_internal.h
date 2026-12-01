#ifndef LLM_INTERNAL_H
#define LLM_INTERNAL_H

#include "llm_runtime.h"

size_t llm_align(size_t value);
uint32_t llm_checksum(const uint8_t *bytes, size_t length);

float llm_rsqrt(float value);
float llm_exp(float value);
void llm_rope(float *values, uint32_t count, uint32_t position,
              uint32_t head_size);

llm_status_t llm_attach_tokenizer(llm_tokenizer_t *tokenizer,
                                  const void *buffer, size_t bytes,
                                  uint32_t expected_vocab, uint8_t *arena,
                                  size_t capacity, size_t *cursor);
int32_t llm_vocab_lookup(const llm_tokenizer_t *tokenizer,
                         const uint8_t *bytes, uint32_t length);
void llm_matvec(const llm_runtime_t *runtime, float *output,
                const float *weights, const float *input,
                uint32_t rows, uint32_t columns);
void llm_matvec_scalar(float *output, const float *weights,
                       const float *input, uint32_t rows, uint32_t columns);

#endif
