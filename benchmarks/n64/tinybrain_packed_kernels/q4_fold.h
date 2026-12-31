#ifndef TB_Q4_FOLD_H
#define TB_Q4_FOLD_H
#include "packed_kernels.h"

/* Q4 band with the scale arithmetic on the RSP. The packet must come from
 * q4_fold.py: each 32-byte trailer holds eight P and eight negated N
 * multipliers, big-endian signed 16-bit, value = round(scale * 2^e). Bit k
 * of e is the low bit of P[k] in the last tile. The CPU never reads the
 * packet, so a landing needs no cache work.
 *
 * Approximate: about 15 bits per scale, and not the CPU's binary32 sums.
 *
 * start returns at once; the packet, input and slot belong to the RSP until
 * finish returns. Two slots let the next band run while the CPU converts
 * the last one: join, start the other slot, then convert. */
enum { TB_PK_Q4F_SLOTS=2, TB_PK_Q4F_RETURN=272 };

bool tb_pk_q4f_start(struct tb_pk_sp *sp, const struct tb_pk_input *input,
                     const void *packet, size_t bytes, unsigned slot);
bool tb_pk_q4f_done(void);                       /* one status read */
bool tb_pk_q4f_join(struct tb_pk_sp *sp, unsigned slot);
void tb_pk_q4f_convert(unsigned slot, float *out);   /* 64 rows; no RSP use */

/* start, join and convert in slot 0. */
bool tb_pk_project_q4_fold(struct tb_pk_sp *sp, const struct tb_pk_input *input,
                           const void *packet, size_t bytes, unsigned rows, float *out);
#endif
