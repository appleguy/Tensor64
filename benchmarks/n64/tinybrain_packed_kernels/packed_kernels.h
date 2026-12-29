#ifndef TB_PACKED_KERNELS_H
#define TB_PACKED_KERNELS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

enum tb_pk_format {
    TB_PK_Q4,
    TB_PK_Q6_HALF, /* Q6 A8 with original big-endian binary16 trailers */
    TB_PK_Q6_FIXED, /* Q6 A8 with big-endian signed 2^-24 trailers */
    TB_PK_Q8_A12,  /* V6A Q8_0 V, 32-column activation groups */
    TB_PK_Q8_A8    /* V6R control, same packet */
};

enum {
    TB_PK_LANES = 8,
    TB_PK_Q4_TILE = 1184, TB_PK_Q6_TILE = 1680,
    TB_PK_Q4_ACT = 528, TB_PK_Q6_ACT = 288,
    TB_PK_Q8_TILE = 2176, TB_PK_Q8_ACT = 512,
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
        struct {
            int16_t code[3][256];
            float scale[24];
        } q8;
    } act;
    float alpha[TB_PK_MAX_SLABS], adjusted[TB_PK_MAX_SLABS];
    bool fixed[TB_PK_MAX_SLABS];
    unsigned cols;
    enum tb_pk_format format;
};

/* Normal or signed-zero FP32 input. Q4/Q6 cols=512 or 768, each nonzero
 * slab peak >= 2^-119. Q8 cols=768, each nonzero group peak must produce
 * a normal FP32 scale. False leaves no usable input. Prepare Q8 in place
 * at its final address (includes SP input writeback). */
bool tb_pk_prepare(struct tb_pk_input *prepared, enum tb_pk_format format,
                   const float *vector, unsigned cols);

/* Exact useful bytes, or 0 for unsupported format/dimensions.
 * Enable Q8 in packed_kernels.c and embed.S with TB_PK_ENABLE_Q8.
 * V6R/A: 64 x 768 only. 3 slabs x 8 row tiles, each 2176 bytes:
 * signed weights [8 groups][32 columns][8 lanes], then original finite
 * little-endian half scales [8 groups][8 lanes]. No padding or headers. */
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
