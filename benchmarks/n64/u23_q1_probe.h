#ifndef TENSOR64_U23_Q1_PROBE_H
#define TENSOR64_U23_Q1_PROBE_H

#include <stdbool.h>

/**
 * Run the U23-Q1 T64-Q1 streamed-layer pipeline benchmark:
 * (a) RSP INT4 GEMV kernel (b1_q14: 4-bit signed packed, Q14 scales, int16 activations)
 *     across shapes 512x512, 512x128, 128x512, 512x1408, 1408x512, 8192x512.
 *     Measures ticks and ticks/MAC vs 0.31 16-bit baseline, verifying against CPU reference.
 * (b) Full layer (2.82M params) and full token (10 layers, 28.2M params, ~14 MB)
 *     double-buffered PI DMA cart->RDRAM streamed pipeline, reporting wall ticks and
 *     verdict (PI-bound vs compute-bound).
 */
bool t64_u23_q1_probe_run(bool expansion_pak);

#endif /* TENSOR64_U23_Q1_PROBE_H */
