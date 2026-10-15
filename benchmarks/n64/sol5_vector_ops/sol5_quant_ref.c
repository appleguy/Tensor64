#include "sol5_quant.h"
#include <math.h>
#include <string.h>

static uint32_t bits(float x) { uint32_t b; memcpy(&b,&x,4); return b; }
static uint32_t rne(uint32_t m, unsigned shift) {
    if (!shift) return m;
    if (shift>24) return 0;
    uint32_t q=m>>shift,r=m&((1u<<shift)-1),h=1u<<(shift-1);
    return q+(r>h || (r==h && (q&1)));
}
static int32_t q24(uint32_t b,int max_exp) {
    unsigned e=(b>>23)&255;
    if (!e) return 0;
    uint32_t m=rne((b&0x7fffff)|0x800000,(unsigned)(127+max_exp-(int)e));
    return b>>31?-(int32_t)m:(int32_t)m;
}
bool sol5_quant_ref_fixed(const float *x,unsigned n,int16_t *act,
                         int32_t *sums,sol5_normq_scale *scale) {
    if (!x||!act||!sums||!scale||n<128||n>4096||n%128) return false;
    uint32_t maximum=bits(1e-8f);
    for (unsigned i=0;i<n;i++) {
        uint32_t b=bits(x[i])&0x7fffffff;
        if (b>=0x7f800000) return false;
        if (b>maximum) maximum=b;
    }
    int e=(int)(maximum>>23)-127;
    if (e < -100 || e > 100) return false;
    if(maximum==bits(1e-8f)) {
        /* The floor can leave only a few nonzero codes. Avoid an extra Q14
         * rounding there: preserve the legacy binary32 multiply exactly. */
        float fs=1e-8f/8191.0f,inv=1.0f/fs;
        for(unsigned g=0;g<n/64;g++) {
            int32_t sum=0;
            for(unsigned j=0;j<64;j++) {
                int32_t q=(int32_t)lrintf(x[g*64+j]*inv);
                act[g*64+j]=(int16_t)q;sum+=q;
            }
            sums[g]=sum;
        }
        *scale=(sol5_normq_scale){0xabd1d600,-40,0};return true;
    }
    uint32_t d=(uint32_t)q24(maximum,e);
    /* d is in [2^23,2^24). Normalize the exact ratio without discarding
     * the numerator's low bit when d/8191 reaches two. */
    uint32_t den=8191; int se=e-23;
    while (d>=2*den) { den*=2; ++se; }
    uint64_t num=(uint64_t)d<<31;
    uint32_t m=(uint32_t)(num/den),r=(uint32_t)(num%den);
    if (2*r>den || (2*r==den && (m&1))) {
        if (++m==0) { m=0x80000000; ++se; }
    }
    for (unsigned g=0;g<n/64;g++) {
        int32_t sum=0;
        for (unsigned j=0;j<64;j++) {
            int32_t t=q24(bits(x[g*64+j]),e);
            uint32_t a=t<0?(uint32_t)-t:(uint32_t)t;
            uint64_t p=(uint64_t)a*8191;uint32_t q=(uint32_t)(p/d),rem=(uint32_t)(p%d);
            q+=(2*rem>d || (2*rem==d && (q&1)));
            int32_t code=t<0?-(int32_t)q:(int32_t)q;
            act[g*64+j]=(int16_t)code;sum+=code;
        }
        sums[g]=sum;
    }
    *scale=(sol5_normq_scale){m,(int16_t)se,0};return true;
}
float sol5_quant_scale_to_float(const sol5_normq_scale *s) {
    return ldexpf((float)s->mantissa_q31,(int)s->exponent2-31);
}
