/* Host arithmetic regression for the opt-in CPU suffix, including short K tails. */
#include <assert.h>
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include "t64_kernels.h"
typedef struct { unsigned rows, cols; const uint8_t *codes, *scales; unsigned scale_exp; } e_mat;
typedef struct { const int16_t *act; const int32_t *sums; float scale; } e_quant;
enum { E_LAYERS = 2, M_WG = 4, M_WU = 5, M_WD = 6 };
static struct { e_mat w[E_LAYERS][7], moe_w[E_LAYERS][3]; } model;
static void kernel_cache_inv(void *p, size_t n) { assert(((uintptr_t)p & 15u) == 0 && (n & 15u) == 0); }
static unsigned e_scale_q15(const e_mat *m, unsigned r, unsigned g) { return t64_mat_get_scale_q15((const t64_mat *)m, r, g); }
#include "g3_cpu_split.h"
static uint32_t state=19;
static uint32_t rnd(void) { state=state*1664525u+1013904223u; return state; }
int main(void) {
    for (unsigned rows=64; rows<=128; rows+=32) for (unsigned cols=32; cols<=160; cols+=32) {
        unsigned groups=(cols+63)/64; size_t code_n=(size_t)rows*cols/2, scale_n=(size_t)(rows/8)*groups*2;
        uint8_t *codes=malloc(code_n), *scales=malloc(scale_n); int16_t *act=malloc(cols*sizeof(*act));
        int32_t *sums=calloc(groups,sizeof(*sums)), *out=calloc(rows,sizeof(*out)), *ref=malloc(rows*sizeof(*ref));
        assert(codes && scales && act && sums && out && ref);
        for(size_t i=0;i<code_n;i++) codes[i]=rnd()>>24;
        for(size_t i=0;i<scale_n;i+=2) { unsigned v=rnd()&32767; scales[i]=v>>8; scales[i+1]=v; }
        for(unsigned i=0;i<cols;i++) act[i]=(int16_t)(rnd()>>16);
        e_mat m={rows,cols,codes,scales,1}; e_quant q={act,sums,1.0f}; t64_quant tq={act,sums,1.0f,cols};
        assert(t64_gemv_i4_q6_exp((const t64_mat *)&m,&tq,m.scale_exp,ref)); assert(g3_cpu_suffix(&m,&q,rows-32,out));
        for(unsigned r=rows-32;r<rows;r++) assert(out[r]==ref[r]);
        free(codes);free(scales);free(act);free(sums);free(out);free(ref);
    }
    assert(g3_cpu_split_matrix(&model.w[1][M_WG])); assert(g3_cpu_split_matrix(&model.moe_w[0][2]));
    assert(!g3_cpu_split_matrix(&model.w[1][0])); puts("CPU suffix exact: PASS");
}
