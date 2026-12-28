#ifndef TB_Q4_NATIVE_WHOLE_H
#define TB_Q4_NATIVE_WHOLE_H

/* Included after struct matvec and the pinned Q4 dot/spacing helpers. */
enum { TB_Q4_K_PROMPT = -2 };
#define TB_QKO_TYPE(count) ((count) > 1 ? TB_Q4_K_PROMPT : BODY_TYPE)

struct tb_q4_native_band {
    const uint8_t *data;
    const struct matvec *jobs;
    int base, rows, stride;
};

static __attribute__((noinline)) void tb_q4_native_pair(const uint8_t *row,
                                                        const float *x,
                                                        const float *y,
                                                        float *a, float *b)
{
    tb_v8_dot_q4_pair(row, x, y, D, a, b);
}

static void tb_q4_native_range(void *state, int a, int b)
{
    const struct tb_q4_native_band *band = state;
    const struct matvec *x = &band->jobs[a];
    float *out_x = x->out + band->base;
    const uint8_t *row = band->data;
    if (b < 0) {
        for (int r = 0; r < band->rows; ++r, row += band->stride)
            out_x[r] = tb_v8_dot_q4(row, x->in, D);
    } else {
        const struct matvec *y = &band->jobs[b];
        float *out_y = y->out + band->base;
        for (int r = 0; r < band->rows; ++r, row += band->stride)
            tb_q4_native_pair(row, x->in, y->in, out_x+r, out_y+r);
    }
}

static __attribute__((noinline)) void tb_q4_native_whole(
    const uint8_t *data, const struct matvec *jobs, int count, int base, int rows, int stride)
{
#ifdef TB_Q4_PAIR_OBSERVE
    TB_Q4_PAIR_OBSERVE(count, base, rows);
#endif
    struct tb_q4_native_band band = {data, jobs, base, rows, stride};
    tb_q4_pair_spaced(count, tb_q4_native_range, &band);
}

static int tb_q4_native_jobs(const struct matvec *jobs, int count, int cols)
{
    if (cols != D || count < 2) return 0;
    for (int i = 0; i < count; ++i)
        if (jobs[i].packed || !jobs[i].out) return 0;
    return 1;
}

#endif
