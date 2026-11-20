#include "t64_kernels.h"
#include <math.h>

void t64_swiglu(const float *gate, const float *up, unsigned f_dim, float *ff_out) {
    unsigned d = 0;
    for (; d + 3 < f_dim; d += 4) {
        float g0 = gate[d],     g1 = gate[d + 1], g2 = gate[d + 2], g3 = gate[d + 3];
        float u0 = up[d],       u1 = up[d + 1],   u2 = up[d + 2],   u3 = up[d + 3];
        float na0 = -g0,        na1 = -g1,        na2 = -g2,        na3 = -g3;
        if (na0 > 87.0f) na0 = 87.0f;
        if (na1 > 87.0f) na1 = 87.0f;
        if (na2 > 87.0f) na2 = 87.0f;
        if (na3 > 87.0f) na3 = 87.0f;
        float e0 = t64_expf(na0);
        float e1 = t64_expf(na1);
        float e2 = t64_expf(na2);
        float e3 = t64_expf(na3);
        ff_out[d]     = (g0 / (1.0f + e0)) * u0;
        ff_out[d + 1] = (g1 / (1.0f + e1)) * u1;
        ff_out[d + 2] = (g2 / (1.0f + e2)) * u2;
        ff_out[d + 3] = (g3 / (1.0f + e3)) * u3;
    }
    for (; d < f_dim; d++) {
        float g = gate[d];
        float na = -g;
        if (na > 87.0f) na = 87.0f;
        float e = t64_expf(na);
        ff_out[d] = (g / (1.0f + e)) * up[d];
    }
}

void t64_vec_add(float *x, const float *res, unsigned dim) {
    unsigned d = 0;
    for (; d + 3 < dim; d += 4) {
        x[d]     = x[d]     + res[d];
        x[d + 1] = x[d + 1] + res[d + 1];
        x[d + 2] = x[d + 2] + res[d + 2];
        x[d + 3] = x[d + 3] + res[d + 3];
    }
    for (; d < dim; d++) {
        x[d] = x[d] + res[d];
    }
}
