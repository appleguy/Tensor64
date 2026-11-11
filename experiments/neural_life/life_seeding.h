/* Morphology-aware alternatives to full-field random phase seeding.
 * 0: historical random (handled by caller)
 * 1: coherent radial seed colonies, toroidal distances, dormant background
 * 2: split local shells, angular perturbation, competing microcolonies
 * Every generated cell is deterministic; same initial planes, no surprise
 * pseudo-random state updates, and no new per-frame neural computation.
 */
#ifndef T64_LIFE_SEEDING_H
#define T64_LIFE_SEEDING_H
#include <stdint.h>
#include <stddef.h>
#ifndef LIFE_ROUND_SEEDS
#define LIFE_ROUND_SEEDS 0
#endif
/* Integer square root keeps the opt-in Euclidean seed deterministic. */
static inline unsigned life_seed_isqrt(unsigned n){
    unsigned root=0,bit=1u<<30;
    while(bit>n)bit>>=2;
    while(bit){
        if(n>=root+bit){n-=root+bit;root=(root>>1)+bit;}
        else root>>=1;
        bit>>=2;
    }
    return root;
}
static inline int life_seed_abs(int v){return v<0?-v:v;}
static inline int life_seed_wrap_delta(int x,int center,int size){
    int d=x-center;
    if(d>size/2)d-=size;
    if(d< -size/2)d+=size;
    return d;
}
static inline void life_seed_colonies(
 uint8_t *old_phase,uint8_t *new_phase,uint8_t *energy,
 int width,int height,int biome,int profile){
    const uint8_t centers[3][4][2]={
        {{16,16},{9,23},{25,8},{16,16}},
        {{16,16},{15,21},{21,17},{16,16}},
        {{5,5},{25,25},{25,5},{5,25}}
    };
    const int count=biome==2?4:3;
    for(int y=0;y<height;y++)for(int x=0;x<width;x++){
        unsigned strongest=0,angle_shift=0,phase_value=0;
        for(int s=0;s<count;s++){
            int cx=centers[biome][s][0]*width/32;
            int cy=centers[biome][s][1]*height/32;
            int dx=life_seed_wrap_delta(x,cx,width);
            int dy=life_seed_wrap_delta(y,cy,height);
            /* Normalize x to 256-coordinate biological aspect ratio. */
            int ax=life_seed_abs(dx)*256/width;
            int ay=life_seed_abs(dy);
#if LIFE_ROUND_SEEDS
            int radius=(int)life_seed_isqrt((unsigned)(ax*ax+ay*ay));
#else
            int hi=ax>ay?ax:ay,lo=ax<ay?ax:ay;
            int radius=hi+(lo>>1);
#endif
            int limit=(biome==1?24:(biome==2?17:29));
            if(radius>=limit)continue;
            unsigned strength=(unsigned)((limit-radius)*6);
            if(strength>255)strength=255;
            if(strength<=strongest)continue;
            strongest=strength;
            /* Profile 2 breaks rotational symmetry with a smooth
             * quadrant-dependent arm offset, still no random pixels. */
            angle_shift=profile==2?(unsigned)((dx<0?4:0)+(dy<0?2:0)):0;
            phase_value=(unsigned)((radius/3+s*5+angle_shift)&15);
        }
        int idx=y*width+x;
        old_phase[idx]=new_phase[idx]=(uint8_t)phase_value;
        energy[idx]=(uint8_t)strongest;
    }
}
#endif
