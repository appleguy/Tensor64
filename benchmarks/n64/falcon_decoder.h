#ifndef TENSOR64_FALCON_DECODER_H
#define TENSOR64_FALCON_DECODER_H

#include <stdbool.h>

/* End-to-end Falcon-H1-Tiny-90M-Instruct (group-64 INT4) decoder: hybrid Mamba2 + GQA
 * attention layers, tied vocabulary head. Weights stream from the ROM filesystem file
 * model_weights.bin (T64FHM01 pack) one slab at a time. */
bool benchmark_falcon_decoder(void);

#endif
