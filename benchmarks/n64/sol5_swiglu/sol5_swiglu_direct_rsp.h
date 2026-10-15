#ifndef SOL5_SWIGLU_DIRECT_RSP_H
#define SOL5_SWIGLU_DIRECT_RSP_H
#include <stdbool.h>
void sol5_swiglu_direct_rsp_init(void);
/* 16-byte aligned buffers; output must be disjoint from both inputs. */
bool sol5_swiglu_direct_rsp_run(const float *gate,const float *up,unsigned n,float *out);
#endif
