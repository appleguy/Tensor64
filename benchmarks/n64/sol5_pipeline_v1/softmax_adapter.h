#ifndef SOL5_SOFTMAX_ADAPTER_H
#define SOL5_SOFTMAX_ADAPTER_H
#include "e2e_core.h"
bool sol5_softmax_attention(e_state *s,unsigned layer);
bool sol5_softmax_canary(void);
void sol5_softmax_host_metrics(void);
#endif
