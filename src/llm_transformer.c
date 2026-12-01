#include "llm_internal.h"

#define LLM_RMS_EPSILON 0.00001f

static void copy(float *output, const float *input, uint32_t count)
{
    for (uint32_t i = 0u; i < count; ++i) output[i] = input[i];
}

static void matvec(float *output, const float *weights, const float *input,
                   uint32_t rows, uint32_t columns)
{
    for (uint32_t row = 0u; row < rows; ++row) {
        float sum = 0.0f;
        const float *weight = weights + (size_t)row * columns;

        for (uint32_t column = 0u; column < columns; ++column) {
            sum += weight[column] * input[column];
        }
        output[row] = sum;
    }
}

static void rmsnorm(float *output, const float *input, const float *weight,
                    uint32_t count)
{
    float sum = 0.0f;
    float scale;

    for (uint32_t i = 0u; i < count; ++i) sum += input[i] * input[i];
    scale = llm_rsqrt(sum / (float)count + LLM_RMS_EPSILON);
    for (uint32_t i = 0u; i < count; ++i) {
        output[i] = weight[i] * (scale * input[i]);
    }
}

static void softmax(float *values, uint32_t count)
{
    float maximum = values[0];
    float total = 0.0f;

    for (uint32_t i = 1u; i < count; ++i) {
        if (values[i] > maximum) maximum = values[i];
    }
    for (uint32_t i = 0u; i < count; ++i) {
        values[i] = llm_exp(values[i] - maximum);
        total += values[i];
    }
    for (uint32_t i = 0u; i < count; ++i) values[i] /= total;
}

void llm_forward(llm_runtime_t *runtime, uint32_t token, uint32_t position)
{
    const llm_model_t *model = &runtime->model;
    const uint32_t head_size = model->dim / model->heads;
    const uint32_t kv_mul = model->heads / model->kv_heads;

    copy(runtime->x, model->embedding + (size_t)token * model->dim, model->dim);
    for (uint32_t layer = 0u; layer < model->layers; ++layer) {
        const float *rms_att = model->rms_att + (size_t)layer * model->dim;
        const float *wq = model->wq + (size_t)layer * model->dim * model->dim;
        const float *wk = model->wk + (size_t)layer * model->dim * model->kv_dim;
        const float *wv = model->wv + (size_t)layer * model->dim * model->kv_dim;
        const float *wo = model->wo + (size_t)layer * model->dim * model->dim;
        const float *rms_ffn = model->rms_ffn + (size_t)layer * model->dim;
        const float *w1 = model->w1 +
            (size_t)layer * model->hidden_dim * model->dim;
        const float *w2 = model->w2 +
            (size_t)layer * model->dim * model->hidden_dim;
        const float *w3 = model->w3 +
            (size_t)layer * model->hidden_dim * model->dim;
        const size_t cache_offset =
            ((size_t)layer * model->context_length + position) * model->kv_dim;
        float *keys = runtime->key_cache + cache_offset;
        float *values = runtime->value_cache + cache_offset;

        rmsnorm(runtime->norm, runtime->x, rms_att, model->dim);
        matvec(runtime->q, wq, runtime->norm, model->dim, model->dim);
        matvec(keys, wk, runtime->norm, model->kv_dim, model->dim);
        matvec(values, wv, runtime->norm, model->kv_dim, model->dim);
        llm_rope(runtime->q, model->dim, position, head_size);
        llm_rope(keys, model->kv_dim, position, head_size);

        for (uint32_t head = 0u; head < model->heads; ++head) {
            const uint32_t kv_head = head / kv_mul;
            float *attention = runtime->att + (size_t)head * model->context_length;
            float *output = runtime->next + head * head_size;

            for (uint32_t time = 0u; time <= position; ++time) {
                const float *key = runtime->key_cache +
                    ((size_t)layer * model->context_length + time) * model->kv_dim +
                    kv_head * head_size;
                float score = 0.0f;

                for (uint32_t i = 0u; i < head_size; ++i) {
                    score += runtime->q[head * head_size + i] * key[i];
                }
                attention[time] = score * llm_rsqrt((float)head_size);
            }
            softmax(attention, position + 1u);
            for (uint32_t i = 0u; i < head_size; ++i) output[i] = 0.0f;
            for (uint32_t time = 0u; time <= position; ++time) {
                const float *value = runtime->value_cache +
                    ((size_t)layer * model->context_length + time) * model->kv_dim +
                    kv_head * head_size;
                const float weight = attention[time];

                for (uint32_t i = 0u; i < head_size; ++i) {
                    output[i] += weight * value[i];
                }
            }
        }
        matvec(runtime->norm, wo, runtime->next, model->dim, model->dim);
        for (uint32_t i = 0u; i < model->dim; ++i) {
            runtime->x[i] += runtime->norm[i];
        }

        rmsnorm(runtime->norm, runtime->x, rms_ffn, model->dim);
        matvec(runtime->ffn_hidden, w1, runtime->norm,
               model->hidden_dim, model->dim);
        matvec(runtime->ffn_gate, w3, runtime->norm,
               model->hidden_dim, model->dim);
        for (uint32_t i = 0u; i < model->hidden_dim; ++i) {
            float value = runtime->ffn_hidden[i];

            value *= 1.0f / (1.0f + llm_exp(-value));
            value *= runtime->ffn_gate[i];
            runtime->ffn_hidden[i] = value;
        }
        matvec(runtime->norm, w2, runtime->ffn_hidden,
               model->dim, model->hidden_dim);
        for (uint32_t i = 0u; i < model->dim; ++i) {
            runtime->x[i] += runtime->norm[i];
        }
    }
    rmsnorm(runtime->norm, runtime->x, model->rms_final, model->dim);
    matvec(runtime->logits, model->classifier, runtime->norm,
           model->vocab_size, model->dim);
}
