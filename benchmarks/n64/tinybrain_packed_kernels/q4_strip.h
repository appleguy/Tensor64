#ifndef TB_PK_Q4_STRIP_H
#define TB_PK_Q4_STRIP_H

#include "packed_kernels.h"

/* Standalone exact Q4 replacement for one complete 64-row packet.
 * Compile q4_strip.c instead of packed_kernels.c and link the usual
 * embeds plus q4_strip_embed.S. Use the stock strict FP flags.
 *
 * As for tb_pk_project, prepared, packet and out are disjoint. Caller
 * owns the 16-byte aligned, DMA-visible packet, including CPU-visible
 * trailers, through synchronous return or successful drain on failure.
 * One bare SP owner including all eight SIG bits, no live overlay,
 * no other SP DMA or concurrent caller. Reuse the same tb_pk_sp until
 * tb_pk_drain. No PI or media. Reject unsupported calls before launch.
 * On SP fault discard output, keep all leases, drain and retire the
 * failed owner. Never feed a partial fold to a fallback. */
bool tb_pk_project_q4_strip(struct tb_pk_sp *sp, const struct tb_pk_input *input,
                            const void *packet, size_t bytes, unsigned rows, float *out);

#ifdef TB_PK_Q4S_TEST
/* Same image, same nine return DMAs. Delay all folds until final HALT. */
bool tb_pk_project_q4_delayed(struct tb_pk_sp *, const struct tb_pk_input *,
                              const void *, size_t, unsigned, float *);
void tb_pk_q4s_poison(void);
bool tb_pk_q4s_guards(unsigned cols);
#ifdef TB_PK_HOST_TEST
extern unsigned tb_pk_q4s_drop;
#endif
#endif
#endif
