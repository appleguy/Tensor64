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
/* Packed variant: one 32-bit word carries the upper endpoint in its low 16
 * bits and the signed (lower-upper) delta in its high 16 bits. The delta is
 * already in [-255,255], so per-pixel interpolation needs no subtraction. */
static inline void life_light_prepare_rows_packed(
    const uint8_t *light, int macro_y,int fine_width,uint32_t *both){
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
            unsigned up=(unsigned)((a*(256-fx)+b*fx)>>8);
            unsigned lo=(unsigned)((c*(256-fx)+d*fx)>>8);
            both[x]=(uint16_t)up|((uint32_t)(uint16_t)((int)lo-(int)up)<<16);
        }
    }
}
static inline int life_light_interpolate_rows_packed_delta(
      const uint32_t *both,int x,int fy){
    uint32_t w=both[x];
    int u=(int)(w&0xffffu);
    int d=(int)((int32_t)w>>16);
    return u+((d*fy)>>8);
}
static inline int life_light_interpolate_rows_packed(
      const uint32_t *both,int x,int fy){
    uint32_t w=both[x];
    int u=(int)(w&0xffffu);
    int l=u+(int)((int32_t)w>>16);
    return (u*(256-fy)+l*fy)>>8;
}
/* Split variant: the two halfwords live in separate 16-bit arrays so MIPS
 * can load u with lhu and signed d with lh directly (no lw/sra/andi). */
static inline void life_light_prepare_rows_split(
    const uint8_t *light, int macro_y,int fine_width,
    uint16_t *upper,int16_t *delta){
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
            unsigned up=(unsigned)((a*(256-fx)+b*fx)>>8);
            unsigned lo=(unsigned)((c*(256-fx)+d*fx)>>8);
            upper[x]=(uint16_t)up;
            delta[x]=(int16_t)((int)lo-(int)up);
        }
    }
}
static inline int life_light_interpolate_rows_split(
      const uint16_t *upper,const int16_t *delta,int x,int fy){
    return (int)upper[x]+(((int)delta[x]*fy)>>8);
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
#ifndef LIFE_TEXTURE_V2
#define LIFE_TEXTURE_V2 0
#endif
#ifndef LIFE_CLAMP_BRANCH
#define LIFE_CLAMP_BRANCH 0
#endif
#ifndef LIFE_TEXTURE_LUT_FOLD
#define LIFE_TEXTURE_LUT_FOLD 0
#endif
#if LIFE_TEXTURE_LUT
#if LIFE_TEXTURE_V2
/* V32: direct signed table in -29..106 (requires no ridge glow) so the
 * MIPS lb sign-extends and the bias add disappears. Same symbol, size and
 * alignment as the biased table: pinned layout is unchanged. */
#if LIFE_RIDGE_GLOW
#error "LIFE_TEXTURE_V2 signed LUT requires LIFE_RIDGE_GLOW=0"
#endif
static int8_t life_texture_detail_lut[16u*256u] __attribute__((aligned(16)));
static inline void life_texture_detail_init(void){
    for(unsigned p=0;p<16u;p++)for(unsigned e=0;e<256u;e++){
        int level=life_phase_energy_light(p,e)+(int)e/3;
        life_texture_detail_lut[(p<<8)|e]=(int8_t)level;
    }
}
#if LIFE_TEXTURE_LUT_FOLD
/* Rows p and 15-p are identical for all energies (phase tint depends only on
 * min(p,15-p)). Fold the phase in 4 integer ops so the hot path touches only
 * the first 2 KiB of the table; full table remains initialized for tests. */
static inline unsigned life_texture_phase_fold(unsigned phase){
    return phase ^ (((unsigned)0u-(phase>>3))&15u);
}
static inline int life_texture_detail(unsigned phase,unsigned energy){
    return (int)life_texture_detail_lut[
        (life_texture_phase_fold(phase&15u)<<8)|energy];
}
static inline int life_texture_detail_fast(unsigned phase,unsigned energy){
    return (int)life_texture_detail_lut[
        (life_texture_phase_fold(phase)<<8)|energy];
}
#else
static inline int life_texture_detail(unsigned phase,unsigned energy){
    return (int)life_texture_detail_lut[((phase&15u)<<8)|energy];
}
/* Fast path invariant: every writer stores phase 0..15. Avoid masking it. */
static inline int life_texture_detail_fast(unsigned phase,unsigned energy){
    return (int)life_texture_detail_lut[(phase<<8)|energy];
}
#endif
#else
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
static inline int life_texture_detail_fast(unsigned phase,unsigned energy){
    return (int)life_texture_detail_lut[(phase<<8)|energy]-28;
}
#endif
/* Branchless exact clamp of the same integer level to [0,255]. */
static inline int life_level_clamp255(int level){
    level &= ~(level>>31);
    int under256=(level-256)>>31;
    return (level & under256) | (255 & ~under256);
}
#if LIFE_TEXTURE_V2 && LIFE_CLAMP_BRANCH
/* In-range is the common case: a single unsigned test catches both <0 and
 * >255, then the cold path splits the two saturation endpoints. */
static inline uint32_t life_level_clamp255_v2(int level){
    if((unsigned)level<256u)return (uint32_t)level;
    return level<0?0u:255u;
}
#else
static inline uint32_t life_level_clamp255_v2(int level){
    return (uint32_t)life_level_clamp255(level);
}
#endif
#endif
#endif
