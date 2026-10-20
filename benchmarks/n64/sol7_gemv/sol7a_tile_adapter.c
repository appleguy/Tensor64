#include "sol7a_tile_adapter.h"
#include <limits.h>
#include <string.h>
/* Exact floor division, including negative arguments, no signed shifts. */
static int64_t floor_div_pow2_16(int64_t x) {
    return x>=0 ? x/65536 : -1-((-1-x)/65536);
}
static uint16_t be16(const uint8_t *p){return (uint16_t)(((unsigned)p[0]<<8)|p[1]);}
static void wr16(uint8_t *p,uint16_t v){p[0]=(uint8_t)(v>>8);p[1]=(uint8_t)v;}
bool sol7a_finish_tile(int64_t out[8],const uint8_t raw[32],
                       int32_t sum,uint16_t scale) {
    if(!out||!raw||scale==0||scale>32767||sum<-64*8191||sum>64*8191)return false;
    for(int lane=0;lane<8;lane++) {
        uint32_t low=be16(raw+2*lane);
        int32_t high=(int16_t)be16(raw+16+2*lane);
        int64_t raw128=(int64_t)high*65536+low;
        int64_t D128=raw128-(int64_t)sum*1024;
        /* D128 is exact multiple of 128. D*scale/512 == D128*scale/65536. */
        if(D128%128 || D128<-(INT64_C(1)<<29)||D128>(INT64_C(1)<<29)) return false;
        int64_t term=floor_div_pow2_16(D128*scale);
        out[lane]+=term; /* int64 accumulation tolerates cancelling intermediate prefixes */
    }
    return true;
}
bool sol7a_finish_rows(int32_t *out,const int64_t *acc,unsigned rows) {
    if(!out||!acc||!rows||rows%8)return false;
    for(unsigned r=0;r<rows;r++) {
        if(acc[r]<INT32_MIN||acc[r]>INT32_MAX)return false;
        out[r]=(int32_t)acc[r];
    }
    return true;
}
/* HOST MODEL only: traces lane accumulator (unsigned LUV byte * signed
 * even) + signed VMADH/VMADN correction. This is NOT a guest VU simulator:
 * it does not model register clamping, VSAR timing, or VCO. Independent
 * kernel tests must compare the guest's planar DMA output.
 */
void sol7a_raw_from_host_oracle(uint8_t raw[32],const uint8_t w[256],
                        const int16_t even[32],const int16_t hi[32],const int16_t lo[32]) {
    memset(raw,0,32);
    for(int lane=0;lane<8;lane++) {
        int64_t accum=0;
        for(int pair=0;pair<32;pair++) {
            uint8_t b=w[pair*8+lane];
            int64_t v=(int64_t)b*128;
            int64_t h=(int64_t)(b>>4);
            accum+=v*even[pair]+h*hi[pair]*65536+h*lo[pair];
        }
        /* Max raw positive/negative n*act*128 per group < 2^31. */
        uint32_t bits=(uint32_t)accum;
        wr16(raw+2*lane,(uint16_t)bits);
        wr16(raw+16+2*lane,(uint16_t)(bits>>16));
    }
}
