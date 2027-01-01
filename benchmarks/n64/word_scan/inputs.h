/* Optional host helpers. Buffers are in RSP byte order. Call once per
 * new state, never per row. No allocation or platform dependencies. */
#ifndef WORD_SCAN_INPUTS_H
#define WORD_SCAN_INPUTS_H
#include <stdint.h>
#include <math.h>
#include <string.h>

static inline void ws16(uint8_t *p, unsigned x) {
    p[0]=(uint8_t)(x>>8); p[1]=(uint8_t)x;
}
static inline void ws_float(uint8_t *p, float f) {
    uint32_t u; memcpy(&u,&f,4); ws16(p,u>>16); ws16(p+2,u);
}
static inline int ws_valid(float f) {
    float a=fabsf(f);
    return a==0 || (a>=0x1p-50f && a<=0x1p50f);
}
static inline void ws_lookup(uint8_t lut[512]) {
    for(int i=0;i<256;i++) {
        float f=(float)(i<128?i:i-256);
        uint32_t u; memcpy(&u,&f,4); ws16(lut+2*i,u>>16);
    }
}
/* peak is the state xmax. The multiplier is shared over the full scan.
 * Return it for auditing the bound. Zero denotes unsupported input. */
static inline float ws_q8(uint8_t *fixed,uint8_t *raw,const float *x,int cols) {
    float peak=0;
    for(int i=0;i<cols;i++) {
        if(!ws_valid(x[i])) return 0;
        if(fabsf(x[i])>peak) peak=fabsf(x[i]);
    }
    float m=peak?8191.f/peak:1.f;
    for(int i=0;i<((cols+127)&~127);i++) {
        float a=i<cols?x[i]:0;
        float v=a*m;
        int q=(int)(v+(v<0?-.5f:.5f));
        ws16(fixed+2*i,(unsigned)q);
        ws_float(raw+4*i,a);
    }
    return m;
}
/* x is the signed byte slab from the existing Q6 quantizer. */
static inline int ws_q6(uint8_t dst[304],const int8_t x[256],float alpha) {
    if(!ws_valid(alpha)) return 0;
    for(int g=0;g<16;g++){
        int sum=0;
        for(int j=0;j<16;j++) {
            int a=x[16*g+j];
            dst[g*16+(j&1)*8+j/2]=(uint8_t)a;
            sum+=a;
        }
        ws16(dst+256+2*g,(unsigned)(-4*sum));
    }
    ws_float(dst+288,alpha);
    memset(dst+292,0,12);
    return 1;
}
#endif
