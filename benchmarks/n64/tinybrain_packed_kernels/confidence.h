#ifndef TB_RT_CONFIDENCE_H
#define TB_RT_CONFIDENCE_H
/* Optional after router.c, finite approved inputs, RNE, no reassociation/FMA.
 * Bounds belong to ONE immutable matrix and the exact pack of those native
 * rows. Revoke on release. Check return before granting the bounds lease. */
#include <math.h>

bool tb_rt_certify(float bounds[2][24], const struct tb_pk_router *m, const uint8_t *le)
{
    if (!bounds || !m || !le) return false;
    for (unsigned r=0; r<24; r++,le+=3072) {
        int shift=m->step[r];
        if (shift < -50 || shift > 1) return false;
        float step=rt_float((uint32_t)(127+shift)<<23);
        float aq=0, aw=0, diff=0;
        for (unsigned i=0;i<768;i++) {
            /* Successful tb_pk_router_pack checked every native weight. */
            float w=rt_float(rt_le(le+4*i));
            float q=(float)m->w[r/8][i][r%8]*step;
            aq+=fabsf(q);
            aw+=fabsf(w);
            diff+=fabsf(w-q);
        }
        bounds[0][r]=aq;
        bounds[1][r]=diff+0.000046f*aw;
    }
    return true;
}

/* Run only after a joined RT_OK for this x. peak = maximum magnitude
 * binary32 bits from that call. ids[] are the four distinct rescored
 * experts. Sort by exact CPU logits, ascending ID on ties, BEFORE softmax.
 * False => run ordinary paired CPU on all 24, never use a partial result.
 * For each excluded j:
 * |ordered CPU - score| <= h ||Wq||1 + peak (||W-Wq||1 + gamma768 ||W||1)
 *                        + u/(1-u) |score|. h is half an x step.
 * 1.001 absorbs RNE in these nonnegative sums, bound and final subtraction.
 * Arg validity cannot establish that a caller still owns the right matrix. */
bool tb_rt_confident(const float bounds[2][24], const float scores[24],
                     const int ids[4], float exact_fourth, uint32_t peak)
{
    if (!bounds || !scores || !ids || !rt_valid(peak) || !peak || !isfinite(exact_fourth))
        return false;
    unsigned mask=0;
    for (unsigned i=0;i<4;i++) {
        if ((unsigned)ids[i]>=24 || (mask&(1u<<ids[i]))) return false;
        mask|=1u<<ids[i];
    }
    float h=rt_float((uint32_t)(126+rt_step(peak))<<23);
    float x=rt_float(peak);
    for (unsigned j=0;j<24;j++) {
        if (mask&(1u<<j)) continue;
        float e=(h*bounds[0][j]+x*bounds[1][j])+6e-8f*fabsf(scores[j]);
        if (!(exact_fourth-scores[j] > 1.001f*e)) return false;
    }
    return true;
}
#endif
/* Author · rate-frontier · Codex GPT-6 · 01a2b940-8c88-7dd0-9cb7-57f139d15df0 · trial-r79.1 */
