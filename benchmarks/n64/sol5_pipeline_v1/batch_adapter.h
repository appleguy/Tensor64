#ifndef SOL5_BATCH_ADAPTER_H
#define SOL5_BATCH_ADAPTER_H
#include "e2e_core.h"
/* Independent projections with one input quantization and one RSP fence.
 * up to three matrices; all columns must match, rows <= E_F. */
bool sol5_batch_linears(e_state *s,const e_backend *be,const e_mat *const *mat,
                       unsigned count,const e_quant *q,float *const *out);
bool sol5_batch_canary(const e_model *m,e_state *s);
#endif
