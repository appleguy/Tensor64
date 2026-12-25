#define LIFE_FINE_WIDE 1
#define LIFE_RSP_VEC2 1
#define LIFE_RSP_V30 1
#define LIFE_DIAG_GATE 1
#define LIFE_MIX_NUCLEATION 0
#define LIFE_VEC2_FAST_PACK 1
#define LIFE_VEC2_PACK_V2 0
#include "rsp_fine_vec2.h"

static inline uint32_t mv2(uint32_t h,unsigned limit,unsigned energy){
    uint32_t x=h^0xa70c0a1du;
    unsigned gate=(unsigned)((x&0x1c00u)==0u);
    unsigned seed=(unsigned)((x&0x3ffu)<limit);
    return energy|(seed<<8)|(gate<<9);
}

#define M4(O) do { \
    uint32_t ew_=0;memcpy(&ew_,erow+mx+(O),4);ew_=LIFE_CPU_BE32(ew_); \
    uint32_t m0_=mv2(h,limit,(ew_>>24)&255u); \
    uint32_t m1_=mv2(h+747796405u,limit,(ew_>>16)&255u); \
    uint32_t m2_=mv2(h+2u*747796405u,limit,(ew_>>8)&255u); \
    uint32_t m3_=mv2(h+3u*747796405u,limit,ew_&255u); \
    h+=4u*747796405u; \
    mrow[mx+(O)+0]=(uint16_t)m0_;mrow[mx+(O)+1]=(uint16_t)m1_; \
    mrow[mx+(O)+2]=(uint16_t)m2_;mrow[mx+(O)+3]=(uint16_t)m3_; \
} while(0)

#define BARRIER __asm__ __volatile__("" ::: "memory")

__attribute__((noinline)) void v2_barrier(lf2_input_t *dst,const uint8_t *energy,const uint8_t *driver,uint32_t generation,int tx,int ty){
    const uint32_t genbase=generation*2891336453u;
    const unsigned cell_w=(unsigned)LIFE_FINE_W/32u;
    for(int y=0;y<LF2_H;y++){
        int gy=ty+y,base=gy*LIFE_FINE_W+tx;
        const uint8_t *macrorow=driver+((unsigned)gy*32u/LIFE_FINE_H)*32u;
        const uint8_t *erow=energy+(size_t)base;
        uint32_t h=(uint32_t)base*747796405u+genbase;
        uint16_t *mrow=dst->meta+(size_t)y*LF2_W;
        for(unsigned mx=0;mx<(unsigned)LF2_W;mx+=16u){
            unsigned drv=macrorow[(unsigned)(tx+mx)/cell_w];
            unsigned limit=(drv>56u)?(drv>>5):0u;
            M4(0); BARRIER; M4(4); BARRIER; M4(8); BARRIER; M4(12); BARRIER;
        }
    }
}

__attribute__((noinline)) void v2_loop(lf2_input_t *dst,const uint8_t *energy,const uint8_t *driver,uint32_t generation,int tx,int ty){
    const uint32_t genbase=generation*2891336453u;
    const unsigned cell_w=(unsigned)LIFE_FINE_W/32u;
    for(int y=0;y<LF2_H;y++){
        int gy=ty+y,base=gy*LIFE_FINE_W+tx;
        const uint8_t *macrorow=driver+((unsigned)gy*32u/LIFE_FINE_H)*32u;
        const uint8_t *erow=energy+(size_t)base;
        uint32_t h=(uint32_t)base*747796405u+genbase;
        uint16_t *mrow=dst->meta+(size_t)y*LF2_W;
        for(unsigned mx=0;mx<(unsigned)LF2_W;mx+=4u){
            unsigned drv=macrorow[(unsigned)(tx+mx)/cell_w];
            unsigned limit=(drv>56u)?(drv>>5):0u;
            uint32_t ew;memcpy(&ew,erow+mx,4);ew=LIFE_CPU_BE32(ew);
            uint32_t m0=mv2(h,limit,(ew>>24)&255u);
            uint32_t m1=mv2(h+747796405u,limit,(ew>>16)&255u);
            uint32_t m2=mv2(h+2u*747796405u,limit,(ew>>8)&255u);
            uint32_t m3=mv2(h+3u*747796405u,limit,ew&255u);
            h+=4u*747796405u;
            mrow[mx+0]=(uint16_t)m0;mrow[mx+1]=(uint16_t)m1;
            mrow[mx+2]=(uint16_t)m2;mrow[mx+3]=(uint16_t)m3;
        }
    }
}

__attribute__((noinline)) void v2_unroll4(lf2_input_t *dst,const uint8_t *energy,const uint8_t *driver,uint32_t generation,int tx,int ty){
    const uint32_t genbase=generation*2891336453u;
    const unsigned cell_w=(unsigned)LIFE_FINE_W/32u;
    for(int y=0;y<LF2_H;y++){
        int gy=ty+y,base=gy*LIFE_FINE_W+tx;
        const uint8_t *macrorow=driver+((unsigned)gy*32u/LIFE_FINE_H)*32u;
        const uint8_t *erow=energy+(size_t)base;
        uint32_t h=(uint32_t)base*747796405u+genbase;
        uint16_t *mrow=dst->meta+(size_t)y*LF2_W;
        for(unsigned mx=0;mx<(unsigned)LF2_W;mx+=16u){
            unsigned drv=macrorow[(unsigned)(tx+mx)/cell_w];
            unsigned limit=(drv>56u)?(drv>>5):0u;
            /* barriers only between 4-cell groups */
            M4(0); BARRIER; M4(4); BARRIER; M4(8); BARRIER; M4(12);
        }
    }
}

/* 4px helper with 2-cell intermediate? compute and store immediately per cell? */
__attribute__((noinline)) void v2_seq(lf2_input_t *dst,const uint8_t *energy,const uint8_t *driver,uint32_t generation,int tx,int ty){
    const uint32_t genbase=generation*2891336453u;
    const unsigned cell_w=(unsigned)LIFE_FINE_W/32u;
    for(int y=0;y<LF2_H;y++){
        int gy=ty+y,base=gy*LIFE_FINE_W+tx;
        const uint8_t *macrorow=driver+((unsigned)gy*32u/LIFE_FINE_H)*32u;
        const uint8_t *erow=energy+(size_t)base;
        uint32_t h=(uint32_t)base*747796405u+genbase;
        uint16_t *mrow=dst->meta+(size_t)y*LF2_W;
        for(unsigned mx=0;mx<(unsigned)LF2_W;mx+=16u){
            unsigned drv=macrorow[(unsigned)(tx+mx)/cell_w];
            unsigned limit=(drv>56u)?(drv>>5):0u;
            uint32_t hsave=h;
            for(unsigned k=0;k<16u;k++){
                unsigned e=erow[mx+k];
                mrow[mx+k]=(uint16_t)mv2(h,limit,e);
                h+=747796405u;
            }
            (void)hsave;
        }
    }
}
void call_all(lf2_input_t *d,const uint8_t *p,const uint8_t *e,const uint8_t *dr,uint32_t g,int tx,int ty){
    v2_barrier(d,e,dr,g,tx,ty);
    v2_loop(d,e,dr,g,tx,ty);
    v2_unroll4(d,e,dr,g,tx,ty);
    v2_seq(d,e,dr,g,tx,ty);
}
