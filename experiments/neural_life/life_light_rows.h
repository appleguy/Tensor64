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
/* Exact algebraic form: u*(256-fy)+l*fy == (u<<8)+(l-u)*fy.
 * One multiplier instead of two; arithmetic right shift on VR4300 handles
 * negative differences, matching the original nonnegative weighted sum. */
static inline int life_light_interpolate_row_delta(
      const uint16_t *upper,const uint16_t *lower,int x,int fy){
    int u=upper[x];
    return u+(((int)lower[x]-u)*fy>>8);
}
/* Intrinsic afterglow emphasis. Monotone, zero at zero, bright narrow
 * excitation fronts without any discontinuous pixel-edge overlay. */
static inline int life_energy_ridge(uint8_t energy){
    const unsigned e=(unsigned)energy;
    return (int)((e*e+255u)>>9);
}

/* V31 texture: combine the phase-energy tint and energy glow into one
 * 4 KiB lookup. All 16 phase x 256 energy combinations are generated with
 * the unchanged integer expressions, not approximated. Bias by 28 so both
 * signed tint and optional ridge glow fit in one uint8_t table entry.
 * The table is built once on boot and is immutable during simulation. */
#ifndef LIFE_TEXTURE_LUT
#define LIFE_TEXTURE_LUT 0
#endif
#if LIFE_TEXTURE_LUT
static uint8_t life_texture_detail_lut[16u*256u] __attribute__((aligned(16)));
static inline void life_texture_detail_init(void){
    for(unsigned p=0;p<16u;p++)for(unsigned e=0;e<256u;e++){
        int level=life_phase_energy_light(p,e);
#if LIFE_RIDGE_GLOW
        level+=life_energy_ridge((uint8_t)e);
#else
        level+=(int)e/3;
#endif
        life_texture_detail_lut[(p<<8)|e]=(uint8_t)(level+28);
    }
}
static inline int life_texture_detail(unsigned phase,unsigned energy){
    return (int)life_texture_detail_lut[((phase&15u)<<8)|energy]-28;
}
#endif
#endif
