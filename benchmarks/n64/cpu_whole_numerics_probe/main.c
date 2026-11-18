#include <libdragon.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include "../crash_recovery.h"
#include "../common/t64_status.h"
#include "../sc64aux.h"
#include "../kernels/t64_kernels.h"

enum { MAX_DIM=1024, REPS=8 };
static float x[MAX_DIM], gamma_[MAX_DIM], y[MAX_DIM], up[MAX_DIM];
static int16_t act[MAX_DIM];
static int32_t sums[MAX_DIM/64];
static uint32_t hash(const void *ptr, unsigned bytes) {
    const uint8_t *p=ptr; uint32_t crc=0xffffffffu;
    while (bytes--) { crc^=*p++; for (unsigned k=0;k<8;k++) crc=(crc>>1)^(0xedb88320u & -(crc&1u)); }
    return ~crc;
}
static int sample(unsigned op,unsigned n,unsigned rep) {
    t64_quant q={act,sums,0,0};
    for (unsigned i=0;i<n;i++) { x[i]=((int)(i%31)-15)/16.0f; gamma_[i]=1.0f+(i%5)/16.0f; up[i]=((int)(i%17)-8)/8.0f; y[i]=x[i]; }
    memset(act,0,sizeof act); memset(sums,0,sizeof sums);
    bool ok=true;
    uint32_t start=TICKS_READ();
    switch(op) {
        case 0: ok=t64_quantize_act(x,n,&q); break;
        case 1: ok=t64_norm_quant(x,gamma_,n,&q,y); break;
        case 2: t64_swiglu(x,up,n,y); break;
        case 3: t64_vec_add(y,up,n); break;
        default: return 0;
    }
    uint32_t ticks=TICKS_READ()-start;
    if (op<2) {
        ok=ok && q.cols==n && isfinite(q.scale) && q.scale>0;
        for (unsigned g=0;g<n/64;g++) { int32_t sum=0; for(unsigned i=0;i<64;i++) sum+=act[g*64+i]; if(sum!=sums[g]) ok=false; }
    }
    for(unsigned i=0;i<n;i++) if(!isfinite(y[i])) ok=false;
    uint32_t crc=op<2?hash(act,n*sizeof(act[0])):hash(y,n*sizeof(y[0]));
    debugf("T64NUM,SAMPLE,op=%u,n=%u,rep=%u,ticks=%" PRIu32 ",crc=%08" PRIx32 ",ok=%u\n",op,n,rep,ticks,crc,(unsigned)ok);
    return ok;
}
int main(void) {
    t64_crash_recovery_install();
    t64_status_init("cpu_whole_numerics_probe", "");
    debug_init_usblog(); debug_init_emulog(); sc64aux_init(NULL);
    wait_ms(3000); bool ok=true; const unsigned sizes[]={256,512,768,1024};
    for(unsigned op=0;op<4;op++) for(unsigned s=0;s<4;s++) for(unsigned r=0;r<REPS;r++) { ok &= sample(op,sizes[s],r); sc64aux_poll(); }
    debugf("T64NUM,DONE,ok=%u\n",(unsigned)ok);
    for(;;) { sc64aux_poll(); wait_ms(10); }
}
