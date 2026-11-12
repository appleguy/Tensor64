/* Exact grouped bilinear light interpolation for Neural Life's 32x32
 * macro grid. Horizontal bilinear factors depend on x and macro row,
 * not on the fine y within that row. Cache 2 short rows (<= 2 KiB).
 * No global mutable state, RSP traffic, or new framebuffer.
 */
#ifndef T64_LIFE_LIGHT_ROWS_H
#define T64_LIFE_LIGHT_ROWS_H
#include <stdint.h>
#include <stddef.h>

/* Smooth 16-step triangle: phase 15 wraps to phase 0 with no sawtooth
 * step. Peaks +-28, same amplitude as the old (phase-7)*4 tint.
 * This affects only the display decoder. */
static inline int life_phase_tint(unsigned phase){
    int p=(int)(phase&15u);
    int t=p<8?p:15-p;
    return (t-4)*7;
}
/* Keep the phase tint local to active tissue, with its original amplitude
 * at full excitation. */
static inline int life_phase_energy_light(unsigned phase,unsigned energy){
    int t=life_phase_tint(phase);
    int e_scale=(int)energy+((int)energy>>7);
    return (t*e_scale)>>8;
}

static inline void life_light_prepare_rows(
    const uint8_t *light, int macro_y,int fine_width,
    uint16_t *upper,uint16_t *lower){
    const int sub=fine_width/32;
    const int y0=macro_y*32;
    const int y1=((macro_y+1)&31)*32;
    for(int mx=0;mx<32;mx++){
        const int next=(mx+1)&31;
        const int a=light[y0+mx], b=light[y0+next];
        const int c=light[y1+mx], d=light[y1+next];
        for(int k=0;k<sub;k++){
            const int fx=k*256/sub;
            const int x=mx*sub+k;
            upper[x]=(uint16_t)((a*(256-fx)+b*fx)>>8);
            lower[x]=(uint16_t)((c*(256-fx)+d*fx)>>8);
        }
    }
}
static inline int life_light_interpolate_row(
      const uint16_t *upper,const uint16_t *lower,int x,int fy){
    return (upper[x]*(256-fy)+lower[x]*fy)>>8;
}
/* Intrinsic afterglow emphasis. Monotone, zero at zero, bright narrow
 * excitation fronts without any discontinuous pixel-edge overlay. */
static inline int life_energy_ridge(uint8_t energy){
    const unsigned e=(unsigned)energy;
    return (int)((e*e+255u)>>9);
}
#endif
