/* Experimental scalar integer references; not the deployed shared oracle. */
#ifndef T64_QAT_CANDIDATE_H
#define T64_QAT_CANDIDATE_H
#include "fixed_gate.h"

static inline uint64_t t64_qat_isqrt(uint64_t x) {
    uint64_t r=0, bit=UINT64_C(1)<<62;
    while (bit>x) bit>>=2;
    while (bit) { if (x>=r+bit) { x-=r+bit; r=(r>>1)+bit; } else r>>=1; bit>>=2; }
    return r;
}
/* 512 block-scaled signed-11 codes, integer epsilon correction, Q16 output. */
static inline bool t64_qat_rms512(const int16_t *x, uint32_t eps, int32_t *out) {
    if (!x || !out || eps>UINT32_C(0x7fffffff)) return false;
    uint64_t total=eps;
    for (size_t i=0;i<512;i++) { if (x[i]<-2047 || x[i]>2047) return false; total+=(int32_t)x[i]*(int32_t)x[i]; }
    if (total>UINT32_MAX) return false;
    uint64_t root=t64_qat_isqrt(total<<32); if (!root) root=1;
    for (size_t i=0;i<512;i++) {
        int v=x[i]; uint64_t mag=(uint64_t)(v<0 ? -v : v);
        int32_t q=(int32_t)((mag*UINT64_C(97184015999)+root/2)/root);
        out[i]=v<0 ? -q : q;
    }
    return true;
}
/* Valid (unmasked) Q8.8 scores, Q16.16 probabilities, half-up rounding. */
static inline bool t64_qat_attention(const int16_t *scores,size_t n,uint32_t *out) {
    if (!scores || !out || !n || n>255) return false;
    int32_t maximum=scores[0]; for (size_t i=1;i<n;i++) if (scores[i]>maximum) maximum=scores[i];
    uint32_t sum=0; for(size_t i=0;i<n;i++) sum+=t64_gate_exp((unsigned)(maximum-scores[i]));
    for(size_t i=0;i<n;i++) out[i]=(uint32_t)(((uint64_t)t64_gate_exp((unsigned)(maximum-scores[i]))*65536u+sum/2)/sum);
    return true;
}
#endif
