#ifndef SOL5_STREAM_CONTRACT_H
#define SOL5_STREAM_CONTRACT_H
#include "e2e_core.h"
#include "../kernels/t64_kernels.h"
enum { SOL5_WIDE=4096, SOL5_BANK_MAX=3170304, SOL5_BANK_SMALL=1585152 };
typedef bool (*sol5_wide_gemv_fn)(const e_mat *,const t64_quant *,int32_t *);
typedef struct {
    float norm[512],gate[SOL5_WIDE],up[SOL5_WIDE],ff[SOL5_WIDE],down[512];
    int16_t act[SOL5_WIDE] __attribute__((aligned(16)));
    int32_t sums[SOL5_WIDE/64],q6[SOL5_WIDE];
    uint64_t norm_ticks,quant_ticks,gemv_ticks,epilogue_ticks,act_ticks;
} sol5_wide;
bool sol5_core_load(e_model *m,const uint8_t *b,size_t n);
void sol5_initial_state(e_state *s);
bool sol5_knowledge(e_state *s,sol5_wide *w,const uint8_t *bank,unsigned width,sol5_wide_gemv_fn gemv);
bool sol5_cpu_wide(const e_mat *m,const t64_quant *q,int32_t *out);
/* Called by a private source-pinned copy of e_step after each resident pass. */
bool sol5_after_pass(e_state *s,unsigned pass);
#endif
