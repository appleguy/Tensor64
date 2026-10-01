#ifndef TENSOR64_MODEL_DECODER_H
#define TENSOR64_MODEL_DECODER_H

#include "model_residency.h"

/* Run the first one-prompt, incremental hybrid decode against the loaded pack. */
void benchmark_model_decode(model_runtime_t *runtime);
void model_decoder_release(void);

#endif
