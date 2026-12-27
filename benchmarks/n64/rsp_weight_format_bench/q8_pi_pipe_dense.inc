/* Placement is fixed across arms. Only issue order changes on split bands. */
typedef struct {
    unsigned offset, bytes, part;
} pipe_chunk;

typedef struct {
    pipe_chunk chunks[2];
    unsigned count;
} pipe_plan;

static void build_pipe_plan(bool larger_first, pipe_plan plans[PIPE_BANDS])
{
    for (unsigned band = 0; band < PIPE_BANDS; ++band) {
        unsigned page_left = PIPE_PAGE - pipe_cart_offset(band) % PIPE_PAGE;
        unsigned first = page_left < PIPE_BYTES ? page_left : PIPE_BYTES;
        unsigned second = PIPE_BYTES - first;
        pipe_chunk head = {0, first, 0};
        pipe_chunk tail = {first, second, 1};
        plans[band].count = second ? 2 : 1;
        bool reverse = larger_first && second > first;
        plans[band].chunks[0] = reverse ? tail : head;
        plans[band].chunks[1] = reverse ? head : tail;
    }
}

static __attribute__((noinline))
bool launch_chunk(unsigned band, const pipe_chunk *chunk, bool first, pipe_transfer *trace)
{
    return pipe_launch(band, chunk->offset, chunk->bytes, first, trace);
}

static __attribute__((noinline))
bool join_chunk(unsigned band, const pipe_chunk *chunk, pipe_transfer *trace)
{
    return pipe_join(band, chunk->offset, chunk->bytes, trace);
}

static __attribute__((noinline))
bool finish_band(unsigned band, const pipe_plan *plan, pipe_band *trace)
{
    if (!join_chunk(band, &plan->chunks[0], &trace->transfer[0]))
        return false;
    return plan->count == 1 ||
           (launch_chunk(band, &plan->chunks[1], false, &trace->transfer[1]) &&
            join_chunk(band, &plan->chunks[1], &trace->transfer[1]));
}

static __attribute__((noinline))
bool run_pipe(const pipe_plan plans[PIPE_BANDS], pipe_band bands[PIPE_BANDS])
{
    if (!launch_chunk(0, &plans[0].chunks[0], true, &bands[0].transfer[0]) ||
        !finish_band(0, &plans[0], &bands[0]))
        return false;
    for (unsigned band = 0; band < PIPE_BANDS; ++band) {
        unsigned next = band + 1;
        if (next < PIPE_BANDS &&
            !launch_chunk(next, &plans[next].chunks[0], true, &bands[next].transfer[0]))
            return false;
        bands[band].winner = run_pipe_reduce(&pipe_slots[band % 2].payload,
                                            pipe_logits[band], &bands[band].compute);
        if (next < PIPE_BANDS && !finish_band(next, &plans[next], &bands[next]))
            return false;
    }
    return true;
}

static void pipe_report_band(unsigned pass, unsigned band, const pipe_plan *plan, const pipe_band *t)
{
    REPORT("Q8PIPE,BAND,pass=%u,band=%u,slot=%u,chunks=%u,first_part=%u,"
           "compute_lo=%lu,compute_hi=%lu,sp_in=%lu,run_wait=%lu,sp_out=%lu,reduce=%lu,winner=%d\n",
           pass, band, band % 2, plan->count, plan->chunks[0].part,
           (unsigned long)t->compute.start, (unsigned long)t->compute.end,
           (unsigned long)t->compute.sp_in, (unsigned long)t->compute.run_wait,
           (unsigned long)t->compute.sp_out, (unsigned long)t->compute.reduce, t->winner);
    for (unsigned issue = 0; issue < plan->count; ++issue) {
        const pipe_chunk *c = &plan->chunks[issue];
        const pipe_transfer *x = &t->transfer[issue];
        REPORT("Q8PIPE,CHUNK,pass=%u,band=%u,part=%u,order=%u,offset=%u,bytes=%u,"
               "launch_lo=%lu,len_lo=%lu,launch_hi=%lu,join_lo=%lu,join_hi=%lu,wait=%lu,join_status=0x%lx\n",
               pass, band, c->part, issue, c->offset, c->bytes,
               (unsigned long)x->launch_lo, (unsigned long)x->len_lo, (unsigned long)x->launch_hi,
               (unsigned long)x->join_lo, (unsigned long)x->join_hi,
               (unsigned long)(x->join_hi - x->join_lo), (unsigned long)x->join_status);
    }
}
