#include "rsp_i8.h"
#include <stddef.h>
#include <stdint.h>
void nc_rsp_i8_pack(const int8_t x[NC_RSP_K],
                    const int8_t w[NC_RSP_WEIGHTS],
                    int16_t xp[NC_RSP_K], int16_t wp[NC_RSP_WEIGHTS])
{
    for (int k=0;k<NC_RSP_K;k++) xp[k] = x[k];
    for (int i=0;i<NC_RSP_WEIGHTS;i++) wp[i] = w[i];
}
void nc_rsp_i8_reference(const int8_t x[NC_RSP_K],
                         const int8_t w[NC_RSP_WEIGHTS], int32_t out[NC_RSP_N])
{
    for (int n=0;n<NC_RSP_N;n++) {
        int32_t sum=0;
        for (int k=0;k<NC_RSP_K;k++)
            sum+=(int32_t)x[k]*(int32_t)w[k*NC_RSP_N+n];
        out[n]=sum;
    }
}
void nc_rsp_i8_unpack(const uint16_t planar[2*NC_RSP_N], int32_t out[NC_RSP_N])
{
    for (int n=0;n<NC_RSP_N;n++) {
        const uint32_t bits = ((uint32_t)planar[n+NC_RSP_N]<<16) | planar[n];
        out[n]=(int32_t)bits;
    }
}
