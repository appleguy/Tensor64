#ifndef TENSOR64_SMOL_DECODER_H
#define TENSOR64_SMOL_DECODER_H

#include <stdbool.h>

/* End-to-end SmolLM2-135M-Instruct (group-64 INT4) decoder: tokenized chat prompt
 * in, generated text out. Weights stream from the ROM filesystem file
 * model_weights.bin (T64SMF01 pack) one slab at a time. */
bool benchmark_smol_decoder(void);

#endif
