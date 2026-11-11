/* One 256x240 RGB5551 scanout from 512x240 independent fine cells.
 * Exact two-tap horizontal box filter, round-half-up per 5-bit channel.
 * Reuse in band painter and cursor restoration for coherent reticle erasure.
 */
#ifndef T64_LIFE_DOWNSAMPLE_H
#define T64_LIFE_DOWNSAMPLE_H
#include <stdint.h>
#include <stddef.h>
static inline uint16_t life_rgba16_box2(uint16_t a,uint16_t b){
    unsigned r=(((a>>11)&31u)+((b>>11)&31u)+1u)>>1;
    unsigned g=(((a>>6)&31u)+((b>>6)&31u)+1u)>>1;
    unsigned bl=(((a>>1)&31u)+((b>>1)&31u)+1u)>>1;
    return (uint16_t)((r<<11)|(g<<6)|(bl<<1)|1u);
}
static inline uint16_t life_downsample_pixel(const uint8_t *src,
                const uint8_t *badge,const uint16_t *palette,
                int row,int x,int fine_width){
    int k=row*fine_width+x*2;
    unsigned b0=badge?badge[k]:0,b1=badge?badge[k+1]:0;
    if(b0||b1)return (b0==2||b1==2)?0xd6ff:0x0843;
    return life_rgba16_box2(palette[src[k]],palette[src[k+1]]);
}
#endif
