/* Tensor64 Neural Life: intrinsic 128x120 excitable tissue, CPU band stepping.
 * Pure C shared by native N64 and host tests. No dependence on RSP/RDPQ.
 * Two fine-state buffers 30 KiB, one 15 KiB persistent excitation field.
 * Only the owner-qualified single 120 KiB VI framebuffer is displayed.
 */
#ifndef T64_NEURAL_LIFE_FINE_WORLD_H
#define T64_NEURAL_LIFE_FINE_WORLD_H
#include "life_downsample.h"
#include <stdint.h>
#include <stddef.h>
#include <string.h>

#ifndef LIFE_FINE_DOUBLE
#define LIFE_FINE_DOUBLE 0
#endif
#ifndef LIFE_FINE_WIDE
#define LIFE_FINE_WIDE 0
#endif
#ifndef LIFE_VIDEO_480I
#define LIFE_VIDEO_480I 0
#endif
#ifndef LIFE_PAINT_UNBADGED_FAST
#define LIFE_PAINT_UNBADGED_FAST 0
#endif
#ifndef LIFE_VIDEO_DOWNSAMPLE
#define LIFE_VIDEO_DOWNSAMPLE 0
#endif
#if LIFE_FINE_DOUBLE && LIFE_FINE_WIDE
#error "Select only one intrinsic resolution extension"
#endif
#if LIFE_FINE_WIDE
#define LIFE_FINE_W 512
#define LIFE_FINE_H 240
#elif LIFE_FINE_DOUBLE
#define LIFE_FINE_W 256
#define LIFE_FINE_H 240
#else
#define LIFE_FINE_W 128
#define LIFE_FINE_H 120
#endif
#define LIFE_FINE_CELLS (LIFE_FINE_W*LIFE_FINE_H)

#ifndef LIFE_MIX_NUCLEATION
#define LIFE_MIX_NUCLEATION 0
#endif
/* Mix high coordinate bits into the tested low bits before thresholding.
 * The original linear hash repeats every 1024 cells, i.e. two 512-wide rows. */
#ifndef LIFE_DIAG_GATE
#define LIFE_DIAG_GATE 0
#endif
/* V30: diagonal neighbours count only when hash bits 10..12 are zero (p=1/8),
 * making fronts isotropic (front_sim.py: diag/axis radius 1.41 -> ~1.0). */
static inline unsigned life_fine_diag_gate(uint32_t hash){
    return LIFE_DIAG_GATE?(((hash>>10)&7u)==0u):1u;
}
static inline uint32_t life_fine_nucleation_hash(uint32_t value){
    value^=0xa70c0a1du;
#if LIFE_MIX_NUCLEATION
    value^=value>>16;
    value*=0x7feb352du;
    value^=value>>15;
    value*=0x846ca68bu;
    value^=value>>16;
#endif
    return value;
}

static inline int life_fine_clamp(int v,int lo,int hi){
    return v<lo?lo:(v>hi?hi:v);
}

/* Macro driver is a 32x32 byte grid, e.g. quantized Gray-Scott activator.
 * Updating only one band from old -> new is equivalent to a full step
 * once every band has been computed. This prevents read/write races and
 * makes an exact host reference comparison possible. */
static inline void life_fine_step_band(const uint8_t *oldphase,
                                      uint8_t *newphase,
                                      uint8_t *energy,
                                      const uint8_t *macro_driver,
                                      int first_row,int rows,uint32_t generation) {
    const int last=life_fine_clamp(first_row+rows,0,LIFE_FINE_H);
    for(int y=first_row;y<last;y++) {
        int ym=y==0?LIFE_FINE_H-1:y-1;
        int yp=y==LIFE_FINE_H-1?0:y+1;
        int macro_y=y*32/LIFE_FINE_H;
        for(int x=0;x<LIFE_FINE_W;x++) {
            int xm=(x-1)&(LIFE_FINE_W-1),xp=(x+1)&(LIFE_FINE_W-1);
            int i=y*LIFE_FINE_W+x;
            unsigned phase=oldphase[i]&15u, ahead=(phase+1u)&15u;
            int matches=(oldphase[ym*LIFE_FINE_W+x]==ahead)+
                (oldphase[yp*LIFE_FINE_W+x]==ahead)+
                (oldphase[y*LIFE_FINE_W+xm]==ahead)+
                (oldphase[y*LIFE_FINE_W+xp]==ahead);
            int diag=(oldphase[ym*LIFE_FINE_W+xm]==ahead)+
                (oldphase[ym*LIFE_FINE_W+xp]==ahead)+
                (oldphase[yp*LIFE_FINE_W+xm]==ahead)+
                (oldphase[yp*LIFE_FINE_W+xp]==ahead);
            int driver=macro_driver[macro_y*32+(x*32/LIFE_FINE_W)];
            /* Sparse chemical nucleation, reproducible under any band order;
               high-activity colonies produce more wavefronts. */
            uint32_t hash=life_fine_nucleation_hash((uint32_t)i*747796405u+
                           generation*2891336453u);
            int nucleate=(driver>56 && (hash&1023u)<(unsigned)(driver>>5));
            if(life_fine_diag_gate(hash))matches+=diag;
            newphase[i]=(uint8_t)((matches||nucleate)?ahead:phase);
            /* Local wavefront intensity, not an arbitrary pixel-edge line.
               A slow afterglow makes branching tendrils and repair visible. */
            unsigned kick=matches?(unsigned)(45+matches*20):0u;
            if(nucleate && kick<140u)kick=140u;
            unsigned prev=energy[i];
            unsigned next=(prev*13u+kick*3u+8u)>>4;
            energy[i]=(uint8_t)(next>255?255:next);
        }
    }
}

/* Paint only a contiguous piece of one permanent RGB5551 framebuffer.
 * Current fine tissue is 128x120, exactly half N64 scanout dimensions.
 * No DMA, color resampling, RDP/TMEM, sprite text or second FB needed. */
static inline void life_fine_paint_band(uint16_t *fb,size_t stride,
                                        const uint8_t *indices,
                                        size_t texture_stride,
                                        const uint16_t *palette,
                                        const uint8_t *badge,
                                        int first_row,int rows){
    const int last=life_fine_clamp(first_row+rows,0,LIFE_FINE_H);
    for(int y=first_row;y<last;y++){
        const uint8_t *src=indices+(size_t)y*texture_stride;
#if LIFE_VIDEO_DOWNSAMPLE
        /* Direct 2:1 horizontal gather, only 256 destination iterations.
           Cell version badge remains fixed and cursor restores exactly. */
        const uint8_t *badge_row=badge?badge+(size_t)y*LIFE_FINE_W:NULL;
        for(int x=0;x<LIFE_FINE_W/2;x++)
            fb[(size_t)y*stride+x]=life_downsample_pixel(src,badge_row,
                                                 palette,0,x,LIFE_FINE_W);
#else
#if LIFE_VIDEO_480I && LIFE_PAINT_UNBADGED_FAST
        if(!badge){
            /* The fixed version glyph only occupies the first few tissue
             * rows. Later bands are mask-free: avoid 512 pointless badge
             * loads/tests per row while preserving both VI fields exactly. */
            uint16_t *even=fb+(size_t)(y*2)*stride;
            uint16_t *odd=even+stride;
            for(int x=0;x<LIFE_FINE_W;x++){
                uint16_t c=palette[src[x]];
                even[x]=c;
                odd[x]=c;
            }
            continue;
        }
#endif
        for(int x=0;x<LIFE_FINE_W;x++){
            unsigned cell=badge?(unsigned)badge[y*LIFE_FINE_W+x]:0u;
            uint16_t c=cell?(uint16_t)(cell==2?0xd6ff:0x0843):palette[src[x]];
#if LIFE_VIDEO_480I
            /* 512x480 interlaced presentation of 512x240 biological cells */
            fb[(size_t)(y*2)*stride+x]=c;
            fb[(size_t)(y*2+1)*stride+x]=c;
#elif LIFE_FINE_DOUBLE || LIFE_FINE_WIDE
            fb[(size_t)y*stride+x]=c;
#else
            size_t offset=(size_t)(y*2)*stride+x*2;
            uint32_t pair=((uint32_t)c<<16)|(uint32_t)c;
            memcpy(fb+offset,&pair,sizeof(pair));
            memcpy(fb+offset+stride,&pair,sizeof(pair));
#endif
        }
#endif /* LIFE_VIDEO_DOWNSAMPLE */
    }
}
#endif
