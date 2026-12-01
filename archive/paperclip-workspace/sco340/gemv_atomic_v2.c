/* HOST candidate. Output, scratch and all input storage must not overlap;
 * both output arrays have capacity for m->rows int32_t values. Scratch is
 * unspecified after every call. This wrapper is not a deployed ABI. */
#include "t64_kernels.h"
#include <stdint.h>
#include <string.h>

t64_status t64_gemv_i4_q6_atomic_candidate(const t64_mat *m,
        const t64_quant *q, int32_t *out, int32_t *scratch, size_t capacity) {
    if (!m || !out || !scratch || out == scratch || capacity < m->rows ||
        (size_t)m->rows > SIZE_MAX / sizeof(*out)) return T64_STATUS_ARGUMENT;
    t64_status status = t64_gemv_i4_q6_checked(m, q, scratch);
    if (status == T64_STATUS_OK) memcpy(out, scratch, (size_t)m->rows * sizeof(*out));
    return status;
}
