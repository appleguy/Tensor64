#ifndef TB_PK_Q4_READY_H
#define TB_PK_Q4_READY_H
#include "q4_strip.h"

/* Two independent low IMEM alternatives for the same 64-row Q4S call.
 * dot keeps the control's raw format. ready has the SP widen the two
 * binary16 planes and assemble both signed dots into aligned words.
 * Keep the input object, packet (including trailers), output and SP
 * exclusive until synchronous return or successful drain after failure.
 * Strict FP32 without reassociation or contraction, finite operands with
 * the same arithmetic domain as tb_pk_project. No alternate quantizer.
 * Link q4_ready.c in place of q4_strip.c with the existing embeds and
 * q4_ready_embed.S. The three entry points share one tb_pk_sp.
 * The reader must admit the new tags before making either one resident. */
bool tb_pk_project_q4_dot(struct tb_pk_sp *, const struct tb_pk_input *,
                          const void *, size_t, unsigned, float *);
bool tb_pk_project_q4_ready(struct tb_pk_sp *, const struct tb_pk_input *,
                            const void *, size_t, unsigned, float *);

#ifdef TB_PK_Q4S_TEST
void tb_pk_q4r_poison(void);
bool tb_pk_q4r_guards(unsigned);
#ifdef TB_PK_AUDIT
extern unsigned tb_pk_q4r_bad_bits, tb_pk_q4r_bits_only;
#endif
#endif
#endif
