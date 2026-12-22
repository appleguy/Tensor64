/* Alternate exact-order Q7/INT8 neural kernels for VR4300 study.
 * Changing only the loop order of independent output neurons preserves
 * each neuron's j-ordered integer accumulation and h-ordered float sum.
 */
#ifndef T64_LIFE_NEURAL_LAYOUT_H
#define T64_LIFE_NEURAL_LAYOUT_H
#include <stdint.h>
#include "weights.h"
#ifndef LIFE_APPLY_FAST
#define LIFE_APPLY_FAST 0
#endif
#if LIFE_APPLY_FAST
#include "life_w2_scaled.h"
#endif

_Static_assert(LIFE_H==40 && LIFE_IN==18 && LIFE_C==8,
               "V29 kernel assumes the current 18x40x8 trained weights");

static inline void life_neural_output_from_hidden(
        const float hidden[LIFE_H],float neural[LIFE_C]){
    for(int c=0;c<LIFE_C;c++){
        float a=life_b2[c];
        for(int h=0;h<LIFE_H;h++)
#if LIFE_APPLY_FAST
            a+=hidden[h]*life_w2_scaled[h][c];
#else
            a+=hidden[h]*(float)life_w2[h][c]*LIFE_S2;
#endif
        neural[c]=a*.2f;
    }
}
/* Weight-major: 18 contiguous 40-byte rows. 40 running integer
 * accumulators are a potential D-cache/register-pressure tradeoff.
 */
static inline void life_neural_weight_major(
        const int16_t input[LIFE_IN],float neural[LIFE_C]){
    int32_t acc[LIFE_H]={0};
    float hidden[LIFE_H];
    for(int j=0;j<LIFE_IN;j++){
        const int32_t value=input[j];
        const int8_t *row=life_w1[j];
        for(int h=0;h<LIFE_H;h++)acc[h]+=value*row[h];
    }
    for(int h=0;h<LIFE_H;h++){
        float v=acc[h]*(LIFE_S1/128.f)+life_b1[h];
        hidden[h]=v>0.f?v:0.f;
    }
    life_neural_output_from_hidden(hidden,neural);
}
/* Four independent accumulators in registers. Each group of four h outputs
 * uses adjacent weight bytes, with exact j ordering per output neuron.
 * No 40-element accumulator array is updated inside the hot MAC loop.
 */
static inline void life_neural_group4(
        const int16_t input[LIFE_IN],float neural[LIFE_C]){
    float hidden[LIFE_H];
    for(int base=0;base<LIFE_H;base+=4){
        int32_t a0=0,a1=0,a2=0,a3=0;
        for(int j=0;j<LIFE_IN;j++){
            int32_t v=input[j];
            const int8_t *w=&life_w1[j][base];
            a0+=v*w[0];
            a1+=v*w[1];
            a2+=v*w[2];
            a3+=v*w[3];
        }
        float v0=a0*(LIFE_S1/128.f)+life_b1[base];
        float v1=a1*(LIFE_S1/128.f)+life_b1[base+1];
        float v2=a2*(LIFE_S1/128.f)+life_b1[base+2];
        float v3=a3*(LIFE_S1/128.f)+life_b1[base+3];
        hidden[base]=v0>0.f?v0:0.f;
        hidden[base+1]=v1>0.f?v1:0.f;
        hidden[base+2]=v2>0.f?v2:0.f;
        hidden[base+3]=v3>0.f?v3:0.f;
    }
    life_neural_output_from_hidden(hidden,neural);
}
#endif
