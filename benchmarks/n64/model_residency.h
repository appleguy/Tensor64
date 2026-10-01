#ifndef TENSOR64_MODEL_RESIDENCY_H
#define TENSOR64_MODEL_RESIDENCY_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct {
    const uint8_t *name;
    uint16_t name_bytes;
    uint8_t dtype;
    uint8_t rank;
    uint32_t dimensions[4];
    const uint8_t *data;
    const uint8_t *scales;
    uint32_t data_bytes;
    uint32_t scale_bytes;
} model_tensor_view_t;

typedef struct {
    float *kv_state;
    float *conv_state;
    uint16_t *prompt_ids;
    float *hidden_a;
    float *hidden_b;
    float *mixer_projection;
    float *attention_scores;
    float *attention_output;
    float *ffn_gate;
    float *ffn_up;
    float *ffn_product;
    float *logits;
    int16_t *activation_i16;
    int16_t *hidden_i16;
    int32_t *dot_i32;
    int32_t *readout_dot_i32;
    int8_t *activation_i8;
    int8_t *hidden_i8;
    int16_t *weight_tile;
    size_t state_bytes;
    size_t workspace_bytes;
} model_runtime_workspace_t;

enum {
    MODEL_VARIANT_DENSE_GQA = 0,
    MODEL_VARIANT_SHORTCONV_PERIODIC_GQA = 1,
};

typedef struct {
    uint8_t *pack;
    uint32_t pack_bytes;
    uint32_t variant;
    uint32_t tensor_count;
    model_tensor_view_t *tensors;
    uint8_t checkpoint_hash[32];
    uint8_t manifest_hash[32];
    uint8_t tokenizer_hash[32];
    model_runtime_workspace_t workspace;
} model_runtime_t;

/* Load and validate either frozen miniature INT8 pack and measure live state. */
bool benchmark_model_residency(model_runtime_t *runtime);
void model_runtime_release(model_runtime_t *runtime);

#endif
