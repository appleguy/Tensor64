#ifndef SOL5_FUSION_ADAPTER_H
#define SOL5_FUSION_ADAPTER_H
#include "e2e_core.h"
/* Same prepared SwiGLU + Q24 contracts; integer staging, one RSP fence. */
bool sol5_fusion_adapter(const float *gate,const float *up,unsigned n,e_quant *q);
bool sol5_fusion_canary(void);
#endif
