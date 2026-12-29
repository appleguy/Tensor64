#ifndef TB_PACKED_KERNELS_H
#define TB_PACKED_KERNELS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

enum tb_pk_format {
    TB_PK_Q4,
    TB_PK_Q6_HALF, /* Q6 A8 with original big-endian binary16 trailers */
    TB_PK_Q6_FIXED /* Q6 A8 with big-endian signed 2^-24 trailers */
};

enum {
    TB_PK_LANES = 8,
    TB_PK_Q4_TILE = 1184, TB_PK_Q6_TILE = 1680,
    TB_PK_Q4_ACT = 528, TB_PK_Q6_ACT = 288,
    TB_PK_MAX_ROWS = 128, TB_PK_MAX_SLABS = 3
};

/* Callers keep this object 16-byte aligned and immutable while projecting.
 * One preparation per input/format, reusable across arbitrary bands. */
struct tb_pk_input {
    _Alignas(16) union {
        int16_t q4[TB_PK_MAX_SLABS][TB_PK_Q4_ACT / 2];
        struct {
            int8_t code[256];
            int16_t correction[16];
        } q6[TB_PK_MAX_SLABS];
    } act;
    float alpha[TB_PK_MAX_SLABS], adjusted[TB_PK_MAX_SLABS];
    bool fixed[TB_PK_MAX_SLABS];
    unsigned cols;
    enum tb_pk_format format;
};

/* cols=512 or 768. Normal or signed-zero FP32 input, with each nonzero
 * slab maximum at least 2^-119 for a finite -127/peak. False leaves no usable input. */
bool tb_pk_prepare(struct tb_pk_input *prepared, enum tb_pk_format format,
                   const float *vector, unsigned cols);

/* Exact useful bytes, or 0 for unsupported format/dimensions. */
size_t tb_pk_band_bytes(enum tb_pk_format format, unsigned cols, unsigned rows);

/* Exclusive SP owner. Zero-initialize. On an operation failure, discard
 * outputs and keep control of SP until tb_pk_drain confirms idle. */
struct tb_pk_sp {
    unsigned loaded;
    bool failed;
};

/* Run only with exclusive SP ownership and no unjoined prior SP producer.
 * Packet must have 16B alignment and be ready for both cached metadata
 * reads and physical SP DMA. Reader supplies coherence and holds the lease
 * through return, or through a successful drain on failure. Caller
 * provides a disjoint FP32 output of rows floats.
 * Writes all rows from +0, folding in slab order. Does not touch PI/SD. */
bool tb_pk_project(struct tb_pk_sp *sp, const struct tb_pk_input *prepared,
                   const void *packet, size_t bytes, unsigned rows, float *out);

/* Optional V6HS experiment. Build both C and embed.S with
 * TB_PK_ENABLE_STRIP. Same ownership as project; only Q6 c768 104/72 rows.
 * Uses its own 2496-byte raw lease and performs the final ordered fold. */
#ifdef TB_PK_ENABLE_STRIP
bool tb_pk_project_q6_strip(struct tb_pk_sp *sp, const struct tb_pk_input *prepared,
                            const void *packet, size_t bytes, unsigned rows, float *out);
#endif

/* Success requires SP Halted and no SP DMA pending. Releases code residency
 * so another owner can overwrite IMEM and DMEM. Sticky failure stays set. */
bool tb_pk_drain(struct tb_pk_sp *sp);

#endif
