#ifndef TB_Q4_BAND_TRAVERSAL_H
#define TB_Q4_BAND_TRAVERSAL_H

#include "../order.h"

/* Select one band-local range before advancing to the next range of rows.
 * The callback processes [begin,end) for a pair, or one job if b < 0.
 * Inputs are immutable during the band and all output planes are disjoint.
 * width=1 gives row-major traversal. width=rows gives whole-band pair-major. */
typedef void (*tb_q4_band_visit)(void *state, int begin, int end, int a, int b);
enum tb_q4_band_policy { TB_Q4_SCALAR, TB_Q4_ADJACENT, TB_Q4_SPACED };

struct tb_q4_band_range {
    tb_q4_band_visit visit;
    void *state;
    int begin, end;
};

static inline void tb_q4_band_pair(void *arg, int a, int b)
{
    struct tb_q4_band_range *range = arg;
    range->visit(range->state, range->begin, range->end, a, b);
}

static inline void tb_q4_band_visit_rows(int rows, int jobs, int width,
                                        enum tb_q4_band_policy policy,
                                        tb_q4_band_visit visit, void *state)
{
    if (rows <= 0 || jobs <= 0 || width <= 0) return;
    if (jobs == 1) {
        visit(state, 0, rows, 0, -1);
        return;
    }
    for (int begin = 0; begin < rows;) {
        int end = begin + (width < rows - begin ? width : rows - begin);
        struct tb_q4_band_range range = {visit, state, begin, end};
        if (policy == TB_Q4_SPACED) {
            tb_q4_pair_spaced(jobs, tb_q4_band_pair, &range);
        } else {
            int t = 0;
            if (policy == TB_Q4_ADJACENT)
                for (; t + 1 < jobs; t += 2) visit(state, begin, end, t, t + 1);
            for (; t < jobs; ++t) visit(state, begin, end, t, -1);
        }
        begin = end;
    }
}

#endif
