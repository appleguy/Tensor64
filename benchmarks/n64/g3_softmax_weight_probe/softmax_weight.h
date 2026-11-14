/* Verbatim CPU softmax/weight-quantise block of g3_attention_pipeline (attention_pipeline.h). */
#include <math.h>
#include <stdint.h>
enum { SW_CTX = 256 };
#include "../kernels/t64_kernels.h"
static void sw_softmax_weight(unsigned n, const int32_t *kdots, float qscale, const float *ks, const float *vs,
                              int16_t *wcodes, float *wscale_out) {
    float sc[SW_CTX], mxs=-3.402823466e+38f;
    for (unsigned t=0; t<n; t++) {
        float v=(float)kdots[t]*qscale;
        v=v*ks[t]; v=v*0.125f;
        sc[t]=v; if (v>mxs) mxs=v;
    }
    float sum=0.0f;
    for (unsigned t=0; t<n; t++) { sc[t]=t64_expf(sc[t]-mxs); sum=sum+sc[t]; }
    float maxw=0.0f;
    for (unsigned t=0; t<n; t++) { float w=(sc[t]/sum)*vs[t]; sc[t]=w; if (w>maxw) maxw=w; }
    float ws=maxw/32767.0f;
    if (ws<1e-12f) ws=1e-12f;
    *wscale_out=ws;
    for (unsigned t=0; t<SW_CTX; t++) {
        long c=0;
        if (t<n) { c=lrintf(sc[t]/ws); if (c<0) c=0; if (c>32767) c=32767; }
        wcodes[t]=(int16_t)c;
    }
}
