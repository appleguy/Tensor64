#ifndef T64_FALCON_W8_MATRIX_H
#define T64_FALCON_W8_MATRIX_H
#include <stdbool.h>
#include <stdint.h>

/* T64FHW01: group-major signed byte codes, then big-endian FP16 row base and
 * Q0.15 group scale (32767 denominator). head selects the tied row-W8 path. */
bool falcon_w8_gemv(const uint8_t *slab, uint32_t rows, uint32_t cols,
                    const int16_t *act, float act_scale, bool head, float *out);
/* Same contract as falcon_w8_gemv, from the RSP group dots: dots[g * rows + r] = 256 * dot (int32,
 * the value readout() produces). Body applies the Q0.15 group scale per group; head sums the
 * wrapped words over groups. Bit-identical to the C reference. */
bool falcon_w8_gemv_dots(const uint8_t *slab, uint32_t rows, uint32_t cols,
                         const int32_t *dots, float act_scale, bool head, float *out);
/* Identical epilogue with separately staged group-major metadata. */
bool falcon_w8_gemv_dots_meta(const uint8_t *meta, uint32_t rows, uint32_t cols,
                              const int32_t *dots, float act_scale, bool head, float *out);
bool falcon_w8_embedding(const uint8_t *slab, uint32_t rows, uint32_t cols,
                         uint32_t row, float *out);
bool falcon_w8_embedding_group(const uint8_t codes[32], const uint8_t meta[4], float out[32]);
uint16_t falcon_w8_f32_to_f16(float value);
float falcon_w8_f16_to_f32(uint16_t value);
/* Optional hook called every 32 rows of the CPU epilogue (SD staging pump). */
extern void (*falcon_w8_row_hook)(void);
#endif
