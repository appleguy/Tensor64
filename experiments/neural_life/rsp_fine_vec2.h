/* V20 exact vectorized 64x8 excitable tissue ABI. RSPQ overlay own symbol.
 * 72-wide u16 halo, meta u16 (seed<<8|energy), output u16 (phase<<8|energy).
 * Each task processes 512 cells. BSS 1440+1024+1024 = 3488 B; RSPQ
 * overlay data ~552B. Total DMEM footprint <4096B, verified at build.
 */
#ifndef T64_LIFE_RSP_FINE_VEC2_H
#define T64_LIFE_RSP_FINE_VEC2_H
#include "fine_world.h"
#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include <string.h>
#define LF2_W 64
#define LF2_H 8
#define LF2_STRIDE 72
#define LF2_CELLS (LF2_W*LF2_H)
#define LF2_HALO_BYTES ((LF2_H+2)*LF2_STRIDE*2)
typedef struct {
    uint16_t halo[(LF2_H+2)*LF2_STRIDE];
    uint16_t meta[LF2_CELLS];
} lf2_input_t;
typedef struct { uint16_t encoded[LF2_CELLS]; } lf2_output_t;
_Static_assert(sizeof(lf2_input_t)==2464,"input ABI");
_Static_assert(sizeof(lf2_output_t)==1024,"output ABI");
_Static_assert(offsetof(lf2_input_t,meta)==1440,"metadata DMA offset");

static inline void lf2_pack(lf2_input_t *dst,
       const uint8_t *phase,const uint8_t *energy,const uint8_t *driver,
       uint32_t generation,int tx,int ty){
    memset(dst,0,sizeof(*dst));
    for(int y=0;y<LF2_H+2;y++){
       int gy=(ty+y-1+LIFE_FINE_H)%LIFE_FINE_H;
       for(int x=0;x<LF2_W+2;x++){
          int gx=(tx+x-1+LIFE_FINE_W)%LIFE_FINE_W;
          dst->halo[y*LF2_STRIDE+x]=(uint16_t)(phase[gy*LIFE_FINE_W+gx]&15u);
       }
    }
    for(int y=0;y<LF2_H;y++)for(int x=0;x<LF2_W;x++){
        int gx=tx+x,gy=ty+y,i=gy*LIFE_FINE_W+gx;
        unsigned drv=driver[(gy*32/LIFE_FINE_H)*32+(gx*32/LIFE_FINE_W)];
        uint32_t hash=life_fine_nucleation_hash((uint32_t)i*747796405u +
                       generation*2891336453u);
        unsigned seed=(drv>56 && (hash&1023u)<(drv>>5));
        dst->meta[y*LF2_W+x]=(uint16_t)((life_fine_diag_gate(hash)<<9)|(seed<<8)|energy[i]);
    }
}
/* Efficient CPU packet producer: 66 live halo words per 72-word row,
 * only six padding words cleared. Per-row hash and macro coordinate base
 * are computed once; hash increments by the exact 32-bit cell multiplier.
 * Must be byte-exact with lf2_pack including deterministic zero padding. */
static inline void lf2_pack_fast(lf2_input_t *dst,
       const uint8_t *phase,const uint8_t *energy,const uint8_t *driver,
       uint32_t generation,int tx,int ty){
    for(int y=0;y<LF2_H+2;y++){
        int gy=(ty+y-1+LIFE_FINE_H)%LIFE_FINE_H;
        uint16_t *row=dst->halo+y*LF2_STRIDE;
        for(int x=0;x<LF2_W+2;x++){
            int gx=(tx+x-1+LIFE_FINE_W)%LIFE_FINE_W;
            row[x]=(uint16_t)(phase[gy*LIFE_FINE_W+gx]&15u);
        }
        for(int x=LF2_W+2;x<LF2_STRIDE;x++)row[x]=0;
    }
    const uint32_t genbase=generation*2891336453u;
    for(int y=0;y<LF2_H;y++){
        int gy=ty+y,base=gy*LIFE_FINE_W+tx;
        const uint8_t *macrorow=driver+(gy*32/LIFE_FINE_H)*32;
        uint32_t hash=(uint32_t)base*747796405u+genbase;
        for(int x=0;x<LF2_W;x++){
            unsigned drv=macrorow[(tx+x)*32/LIFE_FINE_W];
            uint32_t nh=life_fine_nucleation_hash(hash);
            unsigned seed=(drv>56 && (nh&1023u)<(drv>>5));
            dst->meta[y*LF2_W+x]=(uint16_t)((life_fine_diag_gate(nh)<<9)|(seed<<8)|energy[base+x]);
            hash+=747796405u;
        }
    }
}
static inline void lf2_oracle(const lf2_input_t *src,lf2_output_t *dst){
    for(int y=0;y<LF2_H;y++)for(int x=0;x<LF2_W;x++){
        int base=(y+1)*LF2_STRIDE+x+1;
        unsigned phase=src->halo[base]&15u,ahead=(phase+1u)&15u;
        unsigned count=0;
        const unsigned gate=(src->meta[y*LF2_W+x]&512u)!=0u;
        for(int dy=-1;dy<=1;dy++)for(int dx=-1;dx<=1;dx++)
            if((dy||dx)&&((dy&&dx)?gate:1u))count+=(src->halo[base+dy*LF2_STRIDE+dx]==ahead);
        int i=y*LF2_W+x;
        int seed=(src->meta[i]&256u)!=0u;
        unsigned kick=count?(45+count*20):0u;
        if(seed&&kick<140)kick=140;
        unsigned after=((src->meta[i]&255u)*13u+kick*3u+8u)>>4;
        unsigned newer=(count||seed)?ahead:phase;
        dst->encoded[i]=(uint16_t)((newer<<8)|after);
    }
}
static inline void lf2_scatter(const lf2_output_t *src,
                               uint8_t *phase,uint8_t *energy,int tx,int ty){
    for(int y=0;y<LF2_H;y++)for(int x=0;x<LF2_W;x++){
        unsigned i=(unsigned)y*LF2_W+x,j=(unsigned)(ty+y)*LIFE_FINE_W+tx+x;
        phase[j]=(uint8_t)(src->encoded[i]>>8);
        energy[j]=(uint8_t)src->encoded[i];
    }
}
#ifdef __mips__
void lf2_init(void);
bool lf2_submit(const lf2_input_t *in,lf2_output_t *out);
bool lf2_wait(lf2_output_t *out);
#if LIFE_FINE_PREFETCH
/* Submit a whole band to one RSPQ fence; packets remain immutable until wait. */
bool lf2_submit_batch(const lf2_input_t *in,lf2_output_t *out,unsigned count);
bool lf2_wait_batch(lf2_output_t *out,unsigned count);
#endif /* LIFE_FINE_PREFETCH */
void lf2_close(void);
#endif
#endif
