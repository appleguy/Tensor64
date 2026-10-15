#ifndef SOL5_ROPE_ADAPTER_H
#define SOL5_ROPE_ADAPTER_H
#include "e2e_core.h"
bool sol5_rope_prepare(const e_model *m);
bool sol5_rope_adapter(const e_model *m,unsigned pos,float *x,unsigned heads);
bool sol5_rope_canary(const e_model *m);
void sol5_rope_host_metrics(void);
#endif
