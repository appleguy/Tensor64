#ifndef TB_PK_HEAD_H
#define TB_PK_HEAD_H
#include "packed_kernels.h"

/* Native packed V8 Q6 HALF output. Does not apply to the tied Q4 variant.
 * Build head.c instead of packed_kernels.c with TB_PK_ENABLE_STRIP, link
 * embed.S and head_embed.S. TB_PK_HEAD_WITH_SOFTMAX selects softmax.c as
 * the underlying kernel bundle and respects TB_PK_SM_WITH_ACTIVATION. */
enum { TB_PK_HEAD_ROWS = 32000, TB_PK_HEAD_BAND = 104, TB_PK_HEAD_MAX = 832 };
enum tb_pk_head_mode { TB_PK_HEAD_CPU, TB_PK_HEAD_RSP };
struct tb_pk_pick { unsigned token; float score; };

/* Caller-owned, single writer. Zero initialize. Only finish publishes.
 * first is the number of rows folded into the running maximum, next is
 * the exact row start expected by band. Intermediate fields are private. */
struct tb_pk_head {
    struct tb_pk_sp *sp;
    const struct tb_pk_input *input;
    float *scores;
    unsigned capacity, first, next, index, scans;
    uint32_t word;
    enum tb_pk_head_mode mode;
    bool active;
};

/* Prepare one normalized 768-float vector via tb_pk_prepare(Q6_HALF)
 * or tb_pk_prepare_rsp before begin. Hold the immutable input, exclusive
 * SP/IMEM/DMEM and a disjoint, 16-byte-aligned cached score window from
 * begin through finish or successful failure drain. Capacity in floats:
 * 104..832 in multiples of 104. CPU and RSP modes both use the same Q6
 * strip. Only the selector differs. Selection covers finite FP32 words
 * with strict greater-than, retaining the first token and its original
 * score bits (including either sign of zero). No normalization here. */
bool tb_pk_head_begin(struct tb_pk_head *s, struct tb_pk_sp *sp,
                      const struct tb_pk_input *input, float *scores,
                      unsigned capacity, enum tb_pk_head_mode mode);

/* Submit each joined, coherent, aligned packet exactly once in vocabulary
 * order. 307 x (104,65520) then (72,45360). Exclude sector padding.
 * On success the caller can release the entire packet including trailers.
 * On any false discard the pass, keep all live leases (including current
 * packet) until tb_pk_drain succeeds. Never retry on a failed SP owner. */
bool tb_pk_head_band(struct tb_pk_head *s, unsigned first,
                     const void *packet, size_t bytes, unsigned rows);

/* Last partial window, then joined SP drain. On false, pick is untouched. */
bool tb_pk_head_finish(struct tb_pk_head *s, struct tb_pk_pick *pick);

#ifdef TB_PK_HEAD_AUDIT
/* Same scoring task, bypass projection for adversarial FP32 test words. */
bool tb_pk_head_test_scores(struct tb_pk_head *s, unsigned count);
#ifdef TB_PK_HOST_TEST
extern bool tb_pk_head_fail_return, tb_pk_head_fail_drain;
#endif
#endif
#endif
