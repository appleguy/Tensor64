#ifndef MATRIX_LAUNCH_H
#define MATRIX_LAUNCH_H
#include <stdint.h>
#include "prepare.h"

/* Native big-endian words on the N64. 16-byte align all three RDRAM bases.
   A batch is at most three positions. Batches follow one another in RDRAM. */
struct matrix_input {
    int16_t code[128];
    uint16_t alpha[4], reserved[4];
};
struct matrix_command {
    uint32_t weights, inputs, outputs, blocks, quartets, positions, stride, reserved;
};
static inline struct matrix_command matrix_command(uint32_t w, uint32_t x, uint32_t y,
        unsigned rows, unsigned groups, unsigned positions) {
    unsigned q=(groups+3)/4;
    return (struct matrix_command){w,x,y,(rows+63)/64,q,positions,q*272,0};
}

/* Index a 128-column record, or a 64-row group of output words.
   'count' is quartets on input, blocks on output. */
static inline unsigned matrix_index(unsigned positions, unsigned pos,
                                    unsigned count, unsigned part) {
    unsigned first=pos-pos%3, p=positions-first;
    return first*count+part*(p<3?p:3)+pos%3;
}

/* Fuse into next FP32 consumer if possible. power = 2^(24-E-e). */
static inline void matrix_decode64(float *restrict dst,const int32_t *restrict sums,float power) {
    for(unsigned i=0;i<64;i+=4) {
        dst[i]=(float)sums[i]*power;
        dst[i+1]=(float)sums[i+1]*power;
        dst[i+2]=(float)sums[i+2]*power;
        dst[i+3]=(float)sums[i+3]*power;
    }
}
#endif
