/* L1 bridge experiment. Keep the polynomial, add order, guarded divides
   and rounding of ../heldout_x5_v6/x5v6_expf.h. Arm bits are independent.
   The measured panel checks all outputs against the pinned CPU oracle. */
#ifndef T64_L1_BRIDGE_H
#define T64_L1_BRIDGE_H
#include <stdint.h>
#include "../heldout_x5_v6/x5v6_expf.h"

#ifdef __mips__
/* L1 stores K0 V0 K1 V1 as 4 positive normal BE halfwords. Spread the
   two independent lanes and add 112 to each exponent. No inter-lane
   carry, rounding or floating-point conversions. Must be 8-byte aligned. */
static inline void expand_two(const uint16_t (*src)[2],float *k,float *v) {
    const uint64_t mask=0x00007fff00007fffull;
    const uint64_t bias=0x3800000038000000ull;
    uint64_t x,lo,hi;
    __asm__ volatile(
        "ld %0,0(%3)\n\t"
        "dsrl %2,%0,16\n\t"
        "and %1,%0,%6\n\t"
        "and %2,%2,%6\n\t"
        "dsll %1,%1,13\n\t"
        "dsll %2,%2,13\n\t"
        "daddu %1,%1,%7\n\t"
        "daddu %2,%2,%7\n\t"
        "sd %1,0(%5)\n\t"
        "sd %2,0(%4)"
        : "=&r"(x),"=&r"(lo),"=&r"(hi)
        : "r"(src),"r"(k),"r"(v),"r"(mask),"r"(bias) : "memory");
}
#endif

static inline void prefix_exps(float x,float y,float *a,float *b) {
#ifdef __mips__
    /* Avoid adjacent multiplies even in hand-scheduled code. No FMA.
       Independent dependency chains, not simultaneous FPU operations. */
    const float A = 0x1.715476p+0f, M = 12582912.0f, L = 0x1.62e43p-1f, c7 = 0x1.a01a02p-13f, c6 = 0x1.6c16c2p-10f,
        c5 = 0x1.111112p-7f, c4 = 0x1.555556p-5f, c3 = 0x1.555556p-3f, c2 = 0.5f, c1 = 1.0f;
    float u,v,p,q;
    int32_t n,m,r,s;
    __asm__(
        "mul.s %0,%[x],%[A]\n\tnop\n\tmul.s %1,%[y],%[A]\n\tadd.s %2,%0,%[M]\n\t"
        "add.s %3,%1,%[M]\n\tmfc1 %4,%2\n\tmfc1 %5,%3\n\tsub.s %2,%2,%[M]\n\t"
        "sub.s %3,%3,%[M]\n\tsub.s %0,%0,%2\n\tsub.s %1,%1,%3\n\tmul.s %0,%0,%[L]\n\t"
        "sll %4,%4,23\n\tmul.s %1,%1,%[L]\n\tsll %5,%5,23\n\tmul.s %2,%0,%[c7]\n\t"
        "nop\n\tmul.s %3,%1,%[c7]\n\tadd.s %2,%2,%[c6]\n\tadd.s %3,%3,%[c6]\n\t"
        "mul.s %2,%2,%0\n\tnop\n\tmul.s %3,%3,%1\n\tadd.s %2,%2,%[c5]\n\t"
        "add.s %3,%3,%[c5]\n\tmul.s %2,%2,%0\n\tnop\n\tmul.s %3,%3,%1\n\t"
        "add.s %2,%2,%[c4]\n\tadd.s %3,%3,%[c4]\n\tmul.s %2,%2,%0\n\tnop\n\t"
        "mul.s %3,%3,%1\n\tadd.s %2,%2,%[c3]\n\tadd.s %3,%3,%[c3]\n\tmul.s %2,%2,%0\n\t"
        "nop\n\tmul.s %3,%3,%1\n\tadd.s %2,%2,%[c2]\n\tadd.s %3,%3,%[c2]\n\t"
        "mul.s %2,%2,%0\n\tnop\n\tmul.s %3,%3,%1\n\tadd.s %2,%2,%[c1]\n\t"
        "add.s %3,%3,%[c1]\n\tmul.s %2,%2,%0\n\tnop\n\tmul.s %3,%3,%1\n\t"
        "add.s %2,%2,%[c1]\n\tadd.s %3,%3,%[c1]\n\tmfc1 %6,%2\n\tmfc1 %7,%3\n\t"
        "addu %6,%6,%4\n\taddu %7,%7,%5\n\tmtc1 %6,%2\n\tmtc1 %7,%3\n\t"
        : "=&f"(u),"=&f"(v),"=&f"(p),"=&f"(q),"=&r"(n),"=&r"(m),"=&r"(r),"=&r"(s)
        : [x]"f"(x),[y]"f"(y),[A]"f"(A),[M]"f"(M),[L]"f"(L),
          [c7]"f"(c7),[c6]"f"(c6),[c5]"f"(c5),[c4]"f"(c4),[c3]"f"(c3),[c2]"f"(c2),[c1]"f"(c1));
    *a=p;
    *b=q;
#else
    *a=x5v6_expf_core(x);
    *b=x5v6_expf_core(y);
#endif
}

/* Match the original scalar tail and sequential sum exactly, including
   prefixes of odd size. The multiply safety guard concerns assembly only. */
static inline float pair_codes(float *restrict sc,float *restrict av,unsigned n,float mxs,
                               const float *restrict vs,int16_t *restrict o) {
    const float M=12582912.0f;
    float sum=0.0f,best=-1.0f,low=-1.0f;
    unsigned at=0,tie=0;
    for (unsigned i=0;i<n;i+=2) {
        float x=sc[i]-mxs,y=i+1<n?sc[i+1]-mxs:0.0f;
        float e[2];
        if (__builtin_expect(x>=-86.0f && y>=-86.0f,1)) {
            prefix_exps(x,y,&e[0],&e[1]);
        } else {
            e[0]=x < -86.0f?0.0f:x5v6_expf_core(x);
            e[1]=y < -86.0f?0.0f:x5v6_expf_core(y);
        }
        #pragma GCC unroll 2
        for (unsigned j=0;j<2;j++) {
            unsigned t=i+j;
            if (t>=n) break;
            sc[t]=e[j];
            sum+=e[j];
            float z=e[j]*vs[t];
            av[t]=z;
            if (__builtin_expect(z>low,0)) {
                tie=!(z>best*1.000002f);
                if (z>best) { best=z; at=t; low=z*0.999998f; }
            }
        }
    }
    float maxw = (sc[at] / sum) * vs[at];
    if (tie) for (unsigned t = 0; t < n; ++t) { float w = (sc[t] / sum) * vs[t]; if (w > maxw) maxw = w; }
    float ws = maxw / 32767.0f;
    if (ws < 1e-12f) ws = 1e-12f;
    float inv = (best > 1e-20f && ws > 1e-12f) ? 1.0f / (ws * sum) : 0.0f;
    if (inv == 0.0f) {
        for (unsigned t = 0; t < n; ++t) o[t] = (int16_t)x5v6_roundf(((sc[t] / sum) * vs[t]) / ws);
        return ws;
    }
    for (unsigned t = 0; t < n; ++t) {
        float q = av[t] * inv;
        union { float f; int32_t i; } c; c.f = q + M;
        o[t] = (int16_t)c.i;
        if (__builtin_expect(x5v6_absf(q - (c.f - M)) > 0.48f, 0))
            o[t] = (int16_t)x5v6_roundf(((sc[t] / sum) * vs[t]) / ws);
    }
    return ws;
}
#endif
