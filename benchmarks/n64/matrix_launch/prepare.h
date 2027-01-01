#ifndef MATRIX_LAUNCH_PREPARE_H
#define MATRIX_LAUNCH_PREPARE_H
#include <stdint.h>
#include <string.h>

/* Given the original nonnegative FP32 scale per group of 32 codes, return
   e and write alpha[g]. Supply the minimum offline cap, even on a new prompt.
   Returns INT32_MIN for unsupported exponents or a bad limit. Caller handles
   these on CPU before launch. With limit 20039 at most two halvings are needed. */
static inline int matrix_alpha(uint16_t *alpha,const float *scales,unsigned groups,unsigned limit) {
    uint32_t peak=0;
    if (!limit || limit>65535) return INT32_MIN;
    for (unsigned g=0;g<groups;++g) {
        uint32_t b;
        memcpy(&b,&scales[g],4);
        if(b>peak) peak=b;
    }
    if (peak>=0x7f800000u) return INT32_MIN;
    int e=peak ? 142-(int)(peak>>23) : 0;
    /* With a 15-bit cap, one or two halvings suffice for any normal peak.
       At e-1 the peak in units is the 24-bit significand / 512. Compare
       against limit+0.5 using integers, including the tie. */
    int fast=(peak>>23)!=0 && limit>=16384 && limit<32768;
    if (fast) {
        uint32_t mant=(peak&0x7fffffu)|0x800000u;
        e-=1+(mant >= (limit*512u+256u));
    }
    uint32_t b=(uint32_t)(127+e/2)<<23;
    float hi,lo,max;
    memcpy(&hi,&b,4);
    b=(uint32_t)(127+e-e/2)<<23;
    memcpy(&lo,&b,4);
    memcpy(&max,&peak,4);
    if(!fast && limit!=65535) {
        float units=max*hi*lo;
        while((unsigned)(units+.5f)>limit) {units*=.5f; lo*=.5f; --e;}
    }
    for (unsigned g=0;g<groups;++g) {
        int a=(int)(scales[g]*hi*lo+.5f);
        alpha[g]=a<65535?a:65535;
    }
    return e; /* decoded output = (float)sum * 2^(24-E-e) */
}
#endif
