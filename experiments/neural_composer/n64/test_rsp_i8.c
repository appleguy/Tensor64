#include "rsp_i8.h"
#include <stdio.h>
#include <assert.h>
#include <limits.h>
#include <string.h>
static uint32_t rnd=0xabc12345;
static uint32_t next(void){rnd=rnd*1664525u+1013904223u;return rnd;}
int main(void)
{
    int8_t x[NC_RSP_K],w[NC_RSP_WEIGHTS];
    int16_t xp[NC_RSP_K], wp[NC_RSP_WEIGHTS];
    int32_t gold[NC_RSP_N],decoded[NC_RSP_N];
    uint16_t planar[NC_RSP_N*2];
    for (int trial=0;trial<128;trial++) {
        for(int k=0;k<NC_RSP_K;k++)
            x[k]=trial==0 ? 127 : trial==1 ? -128 : (int8_t)(next()>>24);
        for(int i=0;i<NC_RSP_WEIGHTS;i++)
            w[i]=trial==0 ? 127 : trial==1 ? -128 : (int8_t)(next()>>24);
        nc_rsp_i8_pack(x,w,xp,wp);
        for(int k=0;k<NC_RSP_K;k++)assert(xp[k]==x[k]);
        for(int i=0;i<NC_RSP_WEIGHTS;i++)assert(wp[i]==w[i]);
        nc_rsp_i8_reference(x,w,gold);
        for(int i=0;i<NC_RSP_N;i++) {
            uint32_t bits=(uint32_t)gold[i];
            planar[i]=(uint16_t)bits;
            planar[NC_RSP_N+i]=(uint16_t)(bits>>16);
        }
        nc_rsp_i8_unpack(planar,decoded);
        assert(memcmp(gold,decoded,sizeof(gold))==0);
        for(int i=0;i<NC_RSP_N;i++)
            assert(gold[i]>=-1048576 && gold[i]<=1048576);
    }
    puts("PASS 128 signed INT8 GEMV host reference/packing/planar contracts");
    return 0;
}
