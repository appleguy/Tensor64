#include "t64_kernels.h"
#include <math.h>

void t64_swiglu(const float *gate, const float *up, unsigned f_dim, float *ff_out) {
    for (unsigned d = 0; d < f_dim; d++) {
        float g = gate[d];
        float na = -g;
        if (na > 87.0f) na = 87.0f;
        float e = t64_expf(na);
        ff_out[d] = (g / (1.0f + e)) * up[d];
    }
}

void t64_vec_add(float *x, const float *res, unsigned dim) {
    for (unsigned d = 0; d < dim; d++) {
        x[d] = x[d] + res[d];
    }
}
