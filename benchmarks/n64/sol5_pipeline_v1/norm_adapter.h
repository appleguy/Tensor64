#ifndef SOL5_NORM_ADAPTER_H
#define SOL5_NORM_ADAPTER_H
#include "e2e_core.h"
#include "../kernels/t64_kernels.h"
bool sol5_norm_adapter(const float *x,const float *g,unsigned n,t64_quant *q,float *unused_y);
bool sol5_norm_canary(const e_model *m);
void sol5_norm_host_metrics(void);
#endif
