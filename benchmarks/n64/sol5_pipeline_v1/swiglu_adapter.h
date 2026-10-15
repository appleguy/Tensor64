#ifndef SOL5_SWIGLU_ADAPTER_H
#define SOL5_SWIGLU_ADAPTER_H
#include "e2e_core.h"
bool sol5_swiglu_adapter(const float *g,const float *u,unsigned n,float *out);
bool sol5_swiglu_canary(void);
void sol5_swiglu_host_metrics(void);
#endif
