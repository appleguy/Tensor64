/* V31 RSP first-layer ABI (see rsp_neural_l1.S). Exact int32 per hidden neuron. */
#ifndef T64_LIFE_RSP_NEURAL_L1_H
#define T64_LIFE_RSP_NEURAL_L1_H
#include <stdint.h>
#include <stdbool.h>
#define LN_CELLS 256
#define LN_IN 18
#define LN_INP 24
#define LN_H 40
typedef struct {
    int16_t w1[LN_IN*LN_H];
    int16_t in[LN_CELLS*LN_INP];
} ln_input_t;
typedef struct { int16_t hm[LN_CELLS*5*16]; } ln_output_t; /* per block: HI[8],MD[8] */
_Static_assert(sizeof(ln_input_t)==1440+LN_CELLS*48,"ln input ABI");
_Static_assert(sizeof(ln_output_t)==LN_CELLS*160,"ln output ABI");
static inline int32_t ln_acc(const ln_output_t *o,int cell,int h){
    const int16_t *b=&o->hm[cell*80+(h>>3)*16];
    return (int32_t)(((uint32_t)(uint16_t)b[h&7]<<16)|(uint16_t)b[8+(h&7)]);
}
bool ln_init(void);
bool ln_submit(const ln_input_t *in,ln_output_t *out); /* 16-byte aligned */
bool ln_wait(ln_output_t *out);
#endif
