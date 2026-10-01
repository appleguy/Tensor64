#ifndef TENSOR64_MODEL_DECODER_H
#define TENSOR64_MODEL_DECODER_H

#include "model_residency.h"

/* Run the first one-prompt, incremental hybrid decode against the loaded pack. */
void benchmark_model_decode(model_runtime_t *runtime);
void model_decoder_release(void);

#if defined(T64_MODEL_NATIVE_HOST)
bool t64_model_native_trace(model_runtime_t *runtime,
    const uint16_t *generated_ids, uint32_t generated_count,
    uint32_t trace_end);
#endif

#endif
