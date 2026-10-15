#ifndef SOL5_SOFTMAX_RSP_H
#define SOL5_SOFTMAX_RSP_H

#include "sol5_softmax.h"

/* libdragon/rspq target interface; buffers remain owned by the caller. */
Sol5SoftmaxStatus sol5_softmax_rsp_init(void);
void sol5_softmax_rsp_close(void);

/*
 * Enqueue all 8 query heads without waiting. Inputs/outputs must remain alive
 * and unchanged until wait8. The return value reports queue/argument status
 * only; after wait8, each output's status field reports that head's
 * arithmetic/input status.
 */
Sol5SoftmaxStatus sol5_softmax_enqueue8(
    const Sol5SoftmaxInput input[SOL5_QUERY_HEADS],
    Sol5SoftmaxOutput output[SOL5_QUERY_HEADS]);

/* One flush and one syncpoint wait for the whole 8-head attention call. */
void sol5_softmax_wait8(void);
/* Synchronous convenience call; returns the first per-head non-OK status. */
Sol5SoftmaxStatus sol5_softmax_run8(
    const Sol5SoftmaxInput input[SOL5_QUERY_HEADS],
    Sol5SoftmaxOutput output[SOL5_QUERY_HEADS]);

#endif
