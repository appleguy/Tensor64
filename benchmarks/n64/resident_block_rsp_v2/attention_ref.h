#ifndef T64_RESIDENT_BLOCK_RSP_V2_ATTENTION_REF_H
#define T64_RESIDENT_BLOCK_RSP_V2_ATTENTION_REF_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RA_QUERY_HEADS 8
#define RA_KV_HEADS 2
#define RA_HEAD_DIM 64
#define RA_CONTEXT 128
#define RA_HEADS_PER_KV (RA_QUERY_HEADS / RA_KV_HEADS)
#define RA_K_BANK_BYTES (RA_CONTEXT * RA_HEAD_DIM)
#define RA_V_BANK_BYTES (RA_CONTEXT * RA_HEAD_DIM)

#if defined(_MSC_VER)
#define RA_ALIGN16 __declspec(align(16))
#elif defined(__GNUC__) || defined(__clang__)
#define RA_ALIGN16 __attribute__((aligned(16)))
#else
#define RA_ALIGN16
#endif

/*
 * Query-head-major scratch. Every member offset is a multiple of 16 bytes,
 * and the struct itself is 16-byte aligned on GCC/Clang/MSVC targets.
 */
typedef struct RA_ALIGN16 ra_workspace {
    int16_t q_codes[RA_QUERY_HEADS * RA_HEAD_DIM];
    float q_scales[RA_QUERY_HEADS];
    int32_t score_dots[RA_QUERY_HEADS * RA_CONTEXT];
    int16_t weight_codes[RA_QUERY_HEADS * RA_CONTEXT];
    float weight_scales[RA_QUERY_HEADS];
    int32_t value_dots[RA_QUERY_HEADS * RA_HEAD_DIM];
} ra_workspace;

/* Quantize each query head symmetrically to [-8191, 8191]. */
bool ra_prepare_queries(const float q[RA_QUERY_HEADS * RA_HEAD_DIM],
                        ra_workspace *workspace);

/*
 * One KV-head K bank is [posblock16][dim64][poslane8], where
 * posblock = token / 8 and poslane = token % 8. q_codes has 64 entries.
 */
bool ra_key_cpu(const int8_t *packed_k, const int16_t q_codes[RA_HEAD_DIM],
                int32_t out[RA_CONTEXT]);

/*
 * ks and vs are [kv_head=2][token=128]. Scores and output weights are
 * query-head-major in workspace. Each GQA group maps through head / 4.
 */
bool ra_softmax_weights(const float *ks, const float *vs,
                        ra_workspace *workspace);

/* One KV-head V bank is [token=128][dim=64]. */
bool ra_value_cpu(const int8_t *packed_v,
                  const int16_t weight_codes[RA_CONTEXT],
                  int32_t out[RA_HEAD_DIM]);

/* Reconstruct the 8 x 64 FP32 attention vectors. */
bool ra_finish(const ra_workspace *workspace,
               float out[RA_QUERY_HEADS * RA_HEAD_DIM]);

/* Full portable CPU reference; K/V banks each contain two contiguous heads. */
bool ra_attention_cpu(const float q[RA_QUERY_HEADS * RA_HEAD_DIM],
                      const int8_t *packed_k_banks,
                      const int8_t *packed_v_banks,
                      const float *ks, const float *vs,
                      float out[RA_QUERY_HEADS * RA_HEAD_DIM],
                      ra_workspace *workspace);

#ifdef __cplusplus
}
#endif

#endif
