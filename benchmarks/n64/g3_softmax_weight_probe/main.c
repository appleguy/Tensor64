#include <libdragon.h>
#include <inttypes.h>
#include <stdint.h>
#include <string.h>
#include "../crash_recovery.h"
#include "../common/t64_status.h"
#include "../sc64aux.h"
#include "softmax_weight.h"

enum { REPS=8 };
static int32_t kdots[SW_CTX]; static float ks[SW_CTX], vs[SW_CTX];
static int16_t wcodes[SW_CTX] __attribute__((aligned(64)));
static uint32_t hash(const void *ptr, unsigned bytes) {
    const uint8_t *p=ptr; uint32_t crc=0xffffffffu;
    while (bytes--) { crc^=*p++; for (unsigned k=0;k<8;k++) crc=(crc>>1)^(0xedb88320u & -(crc&1u)); }
    return ~crc;
}
/* pattern 0: smooth; 1: peaky (one dominant key); 2: pseudo-random */
static void fill(unsigned pat, unsigned n) {
    uint32_t r=12345u+pat;
    for (unsigned t=0;t<SW_CTX;t++) {
        r=r*1664525u+1013904223u;
        kdots[t]= pat==0 ? (int32_t)(t%61)*700-20000 : pat==1 ? (t==n/3 ? 900000 : (int32_t)(r>>20)-2048) : (int32_t)(r>>12)-(1<<19);
        ks[t]=0.5f+(float)(t%7)/8.0f; vs[t]=0.25f+(float)(t%5)/4.0f;
    }
}
static int sample(unsigned pat, unsigned n, unsigned rep) {
    fill(pat,n); memset(wcodes,0,sizeof wcodes); float ws=0;
    uint32_t start=TICKS_READ();
    sw_softmax_weight(n,kdots,0.0123f,ks,vs,wcodes,&ws);
    uint32_t ticks=TICKS_READ()-start;
    union{float f;uint32_t u;} cv={ws};
    bool ok = ws>0 && ws==ws;
    uint32_t crc=hash(wcodes,sizeof wcodes);
    debugf("T64SW,SAMPLE,pat=%u,n=%u,rep=%u,ticks=%" PRIu32 ",crc=%08" PRIx32 ",ws=%08" PRIx32 ",ok=%u\n",pat,n,rep,ticks,crc,cv.u,(unsigned)ok);
    return ok;
}
int main(void) {
    t64_crash_recovery_install();
    t64_status_init("g3_softmax_weight_probe", "");
    debug_init_usblog(); debug_init_emulog(); sc64aux_init(NULL);
    wait_ms(3000); bool ok=true; const unsigned sizes[]={32,64,128,200,256};
    for(unsigned pat=0;pat<3;pat++) for(unsigned s=0;s<5;s++) for(unsigned r=0;r<REPS;r++) { ok &= sample(pat,sizes[s],r); sc64aux_poll(); }
    debugf("T64SW,DONE,ok=%u\n",(unsigned)ok);
    for(;;) { sc64aux_poll(); wait_ms(10); }
}
