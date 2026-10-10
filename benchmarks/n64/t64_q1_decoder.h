#ifndef TENSOR64_T64_Q1_DECODER_H
#define TENSOR64_T64_Q1_DECODER_H

#include <stdbool.h>

/* End-to-end T64-Q1 (32.39M params, d_model=512, 10 layers, b1_q14 format)
 * native N64 inference decoder. Generates tokens from prompt, streaming
 * non-resident layers from cart ROM via double-buffered PI DMA. */
bool t64_q1_decoder_run(bool expansion_pak);

#endif
