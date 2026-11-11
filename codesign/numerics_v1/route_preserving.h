/* Candidate route-preserving split; not a deployed shared C oracle. */
#ifndef T64_ROUTE_PRESERVING_H
#define T64_ROUTE_PRESERVING_H
#include <math.h>
#include "fixed_gate.h"
/* logits are f32, q are already-quantized s16 Q8.8. Caller must establish
 * conversion/clipping policy. Reject float ties, nonfinite input, or a q vector
 * whose max does not include the original f32 winner. Return Q16 gate and ID;
 * this preserves the ID, not the original float gate bits. */
static inline bool t64_route_preserve(const float *logits,const int16_t *q,size_t n,
                                      uint8_t *id,uint32_t *gate) {
    if (!logits || !q || !id || !gate || !n || n>255) return false;
    if (!isfinite(logits[0])) return false;
    size_t best=0; unsigned ties=1;
    for (size_t i=1;i<n;i++) {
        if (!isfinite(logits[i])) return false;
        if (logits[i]>logits[best]) { best=i; ties=1; }
        else if (logits[i]==logits[best]) ties++;
    }
    if (ties!=1) return false;
    for (size_t i=0;i<n;i++) if (q[i]>q[best]) return false;
    uint8_t unused; uint32_t value;
    if (!t64_gate_fixed(q,n,&unused,&value)) return false;
    *id=(uint8_t)best; *gate=value; return true;
}
#endif
