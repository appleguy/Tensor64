#ifndef SOL5_QUANT_ADAPTER_H
#define SOL5_QUANT_ADAPTER_H
#include "e2e_core.h"
bool sol5_quant_adapter(const float *x,unsigned n,e_quant *q);
bool sol5_quant_canary(void);
void sol5_quant_host_metrics(void);
#endif
