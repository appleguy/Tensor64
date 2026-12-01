/* HOST candidate; buffers must be disjoint and sized by caller.
 * Matrix and activation logical widths must match.  The kernel reads exactly
 * m->cols activations; storage padding in a final group is not observed.
 * Partial groups must contain a whole four-column code word per row.
 * On failure published output is unchanged; scratch is unspecified. */
#include "t64_kernels.h"
#include <stdint.h>
#include <string.h>

t64_status t64_gemv_i4_q6_width_candidate(const t64_mat *m,
        const t64_quant *q, int32_t *out, int32_t *scratch, size_t capacity) {
    if (!m || !q || !out || !scratch || out == scratch ||
        m->cols != q->cols || m->cols % 4 != 0 || capacity < m->rows ||
        (size_t)m->rows > SIZE_MAX / sizeof(*out)) return T64_STATUS_ARGUMENT;
    t64_status status = t64_gemv_i4_q6_checked(m, q, scratch);
    if (status == T64_STATUS_OK) memcpy(out, scratch, (size_t)m->rows * sizeof(*out));
    return status;
}
