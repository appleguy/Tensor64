#ifndef TB_V8_Q4_PAIR_ORDER_H
#define TB_V8_Q4_PAIR_ORDER_H

/* Use for native single-band Q/K/O jobs with disjoint destinations and
 * consecutive token slots. The callback writes both original destinations.
 * A singleton has second == -1 and uses the existing scalar path. */
typedef void (*tb_q4_pair_visit)(void *state, int first, int second);

static inline void tb_q4_pair_spaced(int n, tb_q4_pair_visit visit, void *state)
{
    int i = 0;
    for (; i + 3 < n; i += 4) {
        visit(state, i, i + 2);
        visit(state, i + 1, i + 3);
    }
    if (n - i == 3) {
        visit(state, i, i + 2);
        visit(state, i + 1, -1);
    } else if (n - i == 2) {
        visit(state, i, i + 1);
    } else if (n - i == 1) {
        visit(state, i, -1);
    }
}

#endif
