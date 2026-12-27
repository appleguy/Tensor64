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
    return pipe_launch(band, chunk->offset, chunk->bytes, first, trace
#ifdef Q8_PI_PIPE_CHECKPOINT
                       , false
#endif
                       );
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

#ifdef Q8_PI_PIPE_CHECKPOINT
enum pipe_probe_result { PROBE_UNUSED, PROBE_HIT, PROBE_BUSY, PROBE_ERROR };

struct pipe_checkpoint {
    unsigned band, tile;
    uint32_t lo, hi, status;
    enum pipe_probe_result result;
    const pipe_plan *plan;
    pipe_transfer *transfers;
#ifdef Q8_PACKET_RETRY
    pipe_checkpoint *retry;
#endif
};

#ifdef Q8_PI_PIPE_PERIOD
#ifndef Q8_PI_PIPE_FULL_HEAD
_Static_assert(PIPE_BANDS * (sizeof(pipe_band) + sizeof(pipe_plan) + sizeof(pipe_checkpoint)) <= 16384,
               "full-period trace arrays must fit within the benchmark stack budget");
#endif

#ifndef Q8_PACKET_FIXED
static unsigned period_checkpoint_tile(unsigned bytes)
{
    /* Frozen .77: ceil((bytes / 49.33 + 1.612) * 46.875) Count,
     * then ceil((service + 2500) / ((382031 / 3) / 48)).
     * Exact rational arithmetic keeps rounding independent of the FPU. */
    uint64_t numerator = (uint64_t)bytes * 75000u + 1209u * 4933u;
    unsigned service = (numerator + 78928u - 1) / 78928u;
    return ((service + 2500u) * 144u + 382031u - 1) / 382031u;
}
#endif
#endif

#ifdef Q8_PI_PIPE_TILE
enum pipe_tile_arm {
    PIPE_TILE_SERIAL, PIPE_TILE_ORIGINAL, PIPE_TILE_RETIMED,
#ifdef Q8_PI_PIPE_RESIDENT
    PIPE_TILE_RESIDENT, PIPE_TILE_ADJUSTED,
#ifdef Q8_FULL_PACKET
    PIPE_TILE_PACKET_RETIMED,
#ifdef Q8_PACKET_RETRY
    PIPE_TILE_PACKET_ALTERNATE, PIPE_TILE_PACKET_RETRY,
#endif
#endif
#endif
};

/* Frozen .210 forecast, indexed by the incoming band. Unsplit bands are zero. */
#ifndef Q8_PACKET_FIXED
static const uint8_t retimed_tile[] = {
     0, 33, 23, 35,  0, 44, 32, 24,
    36,  0, 44, 32, 25, 36,  0, 42,
    31, 25, 37,  0, 42, 30, 27, 38,
     0, 41, 29, 28, 38,  0, 39, 28,
    28, 40,  0, 39, 27, 29, 38,  0,
    38, 26, 30, 41,  0, 37, 26, 31,
    43,  0, 36, 25, 32, 44,  0, 36,
    24, 32, 44,  0, 35, 23, 33,  0,
};
#ifdef Q8_PI_PIPE_RESIDENT
/* Frozen .272 resident-DMEM forecast, indexed by incoming band. */
static const uint8_t adjusted_tile[sizeof(retimed_tile)] = {
     0, 35, 25, 37,  0, 47, 34, 26,
    39,  0, 47, 34, 27, 39,  0, 45,
    33, 27, 40,  0, 45, 32, 29, 41,
     0, 44, 31, 30, 41,  0, 42, 30,
    30, 43,  0, 42, 29, 31, 41,  0,
    41, 28, 32, 44,  0, 40, 28, 33,
    46,  0, 39, 27, 34, 47,  0, 39,
    26, 34, 47,  0, 38, 25, 35,  0,
};
#endif
#endif
#endif

#ifdef Q8_FULL_PACKET
#include "q8_full_packet_tiles.inc"
#endif
#ifdef Q8_PACKET_FIXED
#include "q8_packet_fixed_tiles.inc"
#endif
#ifdef Q8_PACKET_RETRY
#include "q8_packet_retry_tiles.inc"
#endif

static void build_pipe_checkpoints(const pipe_plan plans[PIPE_BANDS],
                                   pipe_checkpoint checkpoints[PIPE_BANDS]
#ifdef Q8_PACKET_RETRY
                                   , pipe_checkpoint retries[PIPE_BANDS]
#endif
#ifdef Q8_PACKET_FIXED
                                   , const uint8_t schedule[64]
#elif defined(Q8_PI_PIPE_TILE)
                                   , enum pipe_tile_arm arm
#endif
                                   )
{
#ifndef Q8_PI_PIPE_PERIOD
    /* Frozen first-fragment service plus 2500 Count, rounded up to the next
     * of 48 nominal 2653-Count tiles. Table keyed by larger fragment size. */
    static const struct { unsigned bytes, tile; } table[] = {
        {53248, 21}, {55296, 21}, {75776, 29},
        {77824, 29}, {79872, 30}, {102400, 38},
    };
#endif
    for (unsigned band = 1; band < PIPE_BANDS; ++band) {
        if (plans[band].count != 2)
            continue;
#ifdef Q8_PI_PIPE_PERIOD
#ifdef Q8_PACKET_FIXED
        unsigned tile = schedule[band % 64];
#else
        unsigned tile = period_checkpoint_tile(plans[band].chunks[0].bytes);
#ifdef Q8_PI_PIPE_TILE
        if (arm == PIPE_TILE_RETIMED
#ifdef Q8_PI_PIPE_RESIDENT
            || arm == PIPE_TILE_RESIDENT
#endif
            )
            tile = retimed_tile[band % sizeof(retimed_tile)];
#ifdef Q8_PI_PIPE_RESIDENT
        if (arm == PIPE_TILE_ADJUSTED)
            tile = adjusted_tile[band % sizeof(adjusted_tile)];
#ifdef Q8_FULL_PACKET
        if (arm == PIPE_TILE_PACKET_RETIMED)
            tile = packet_retimed_tile[band % sizeof(packet_retimed_tile)];
#ifdef Q8_PACKET_RETRY
        if (arm == PIPE_TILE_PACKET_ALTERNATE)
            tile = packet_alternate_single_tile[band % sizeof(packet_alternate_single_tile)];
        if (arm == PIPE_TILE_PACKET_RETRY)
            tile = packet_primary_tile[band % sizeof(packet_primary_tile)];
#endif
#endif
#endif
#endif
#endif
        checkpoints[band] = (pipe_checkpoint){
            .band = band, .tile = tile,
            .plan = &plans[band],
        };
#ifdef Q8_PACKET_RETRY
        if (arm == PIPE_TILE_PACKET_RETRY) {
            unsigned retry = packet_retry_tile[band % sizeof(packet_retry_tile)];
            if (retry) {
                retries[band] = (pipe_checkpoint){.band = band, .tile = retry, .plan = &plans[band]};
                checkpoints[band].retry = &retries[band];
            }
        }
#endif
#else
        for (unsigned i = 0; i < sizeof(table) / sizeof(table[0]); ++i)
            if (plans[band].chunks[0].bytes == table[i].bytes)
                checkpoints[band] = (pipe_checkpoint){
                    .band = band, .tile = table[i].tile, .plan = &plans[band],
                };
#endif
    }
}

#ifdef Q8_PACKET_RETRY
static __attribute__((noinline)) unsigned pipe_probe(pipe_checkpoint *primary, unsigned tile)
{
    pipe_checkpoint *checkpoint = primary;
    if (tile != primary->tile)
        checkpoint = primary->retry;
#else
static __attribute__((noinline)) void pipe_probe(pipe_checkpoint *checkpoint
#ifndef Q8_PI_PIPE_TILE_LEAN
                                                 , uint32_t *last
#endif
                                                 )
{
#endif
#ifdef Q8_PI_PIPE_TILE_LEAN
    checkpoint->lo = count_read();
#else
    checkpoint->lo = *last;
#endif
#ifdef __mips__
    uint32_t status = *PI_STATUS;
#elif defined(Q8_PACKET_RETRY)
    /* Exercise a primary hit, a retry hit, and a retry that stays busy. */
    unsigned sample = checkpoint->band % 3;
    uint32_t status = host_pending != (int)checkpoint->band ? 4u :
                      (checkpoint == primary ? sample != 0 : sample == 2);
#else
    /* Host exercises clean completion and busy fallback in the same case. */
    uint32_t status = host_pending != (int)checkpoint->band ? 4u : checkpoint->band % 2;
#endif
    checkpoint->status = status;
    if (status & 4u) {
        checkpoint->result = PROBE_ERROR;
    } else if (status & 3u) {
        checkpoint->result = PROBE_BUSY;
    } else {
        pipe_transfer *transfers = checkpoint->transfers;
#ifdef __mips__
        transfers[0].join_lo = count_read();
        transfers[0].join_status = status;
        *PI_STATUS = 2;
        MEMORY_BARRIER();
        transfers[0].join_hi = count_read();
        bool joined = true;
#else
        bool joined = join_chunk(checkpoint->band, &checkpoint->plan->chunks[0], &transfers[0]);
#endif
        const pipe_chunk *suffix = &checkpoint->plan->chunks[1];
        bool launched = joined && pipe_launch(checkpoint->band, suffix->offset, suffix->bytes,
                                              false, &transfers[1], true);
        checkpoint->result = launched ? PROBE_HIT : PROBE_ERROR;
    }
#ifdef Q8_PI_PIPE_TILE_LEAN
    checkpoint->hi = count_read();
#else
    checkpoint->hi = *last = count_read();
#endif
#ifdef Q8_PACKET_RETRY
    if (checkpoint == primary && checkpoint->result == PROBE_BUSY && primary->retry) {
        primary->retry->transfers = primary->transfers;
        return primary->retry->tile;
    }
    return 0;
#endif
}

#ifdef Q8_PACKET_PATH
/* Match the one-argument void checkpoint ABI of the .8 reducer. */
static __attribute__((noinline)) void pipe_probe_single(pipe_checkpoint *checkpoint)
{
    (void)pipe_probe(checkpoint, checkpoint->tile);
}

/* The reducer keeps the next tile in its existing comparison. Only the
 * out-of-line observer updates it, and only when the comparison matched. */
static __attribute__((noinline)) void pipe_probe_deferred(pipe_checkpoint *checkpoint, unsigned *tile)
{
    *tile = pipe_probe(checkpoint, *tile);
}
#endif

static void pipe_report_probe(unsigned pass, const pipe_checkpoint *checkpoint
#ifdef Q8_PACKET_RETRY
                              , const char *kind
#endif
                              )
{
    if (checkpoint->result == PROBE_UNUSED)
        return;
    const char *result = checkpoint->result == PROBE_HIT ? "hit" :
                         checkpoint->result == PROBE_BUSY ? "busy" : "error";
#ifdef Q8_PACKET_RETRY
    REPORT("Q8PIPE,%s,pass=%u,band=%u,tile=%u,lo=%lu,hi=%lu,status=0x%lx,result=%s\n", kind,
#else
    REPORT("Q8PIPE,PROBE,pass=%u,band=%u,tile=%u,lo=%lu,hi=%lu,status=0x%lx,result=%s\n",
#endif
           pass, checkpoint->band, checkpoint->tile, (unsigned long)checkpoint->lo,
           (unsigned long)checkpoint->hi, (unsigned long)checkpoint->status, result);
}
#endif

static __attribute__((noinline))
bool run_pipe(const pipe_plan plans[PIPE_BANDS], pipe_band bands[PIPE_BANDS]
#ifdef Q8_PI_PIPE_CHECKPOINT
              , pipe_checkpoint checkpoints[PIPE_BANDS]
#endif
#ifdef Q8_FULL_PACKET
              , pipe_packet_reducer reduce
#else
#ifdef Q8_PI_PIPE_TILE
              , bool overlap
#endif
#ifdef Q8_PI_PIPE_RESIDENT
              , bool resident
#endif
#endif
              )
{
    if (!launch_chunk(0, &plans[0].chunks[0], true, &bands[0].transfer[0]) ||
        !finish_band(0, &plans[0], &bands[0]))
        return false;
    for (unsigned band = 0; band < PIPE_BANDS; ++band) {
        unsigned next = band + 1;
        if (next < PIPE_BANDS &&
            !launch_chunk(next, &plans[next].chunks[0], true, &bands[next].transfer[0]))
            return false;
#ifdef Q8_PI_PIPE_CHECKPOINT
        pipe_checkpoint *probe = next < PIPE_BANDS ? &checkpoints[next] : &checkpoints[0];
        if (probe->tile)
            probe->transfers = bands[next].transfer;
#endif
#ifdef Q8_FULL_PACKET
        bands[band].winner = reduce(&pipe_slots[band % 2].payload, pipe_logits[band],
                                    &bands[band].compute, probe->tile, probe);
#else
        bands[band].winner = run_pipe_reduce(&pipe_slots[band % 2].payload,
                                            pipe_logits[band], &bands[band].compute
#ifdef Q8_PI_PIPE_CHECKPOINT
                                            , probe->tile, probe
#endif
#ifdef Q8_PI_PIPE_TILE
                                            , overlap
#endif
#ifdef Q8_PI_PIPE_RESIDENT
                                            , resident
#endif
                                            );
#endif
#ifdef Q8_PI_PIPE_CHECKPOINT
        enum pipe_probe_result observed = probe->result;
#ifdef Q8_PACKET_RETRY
        if (observed == PROBE_BUSY && probe->retry && probe->retry->result != PROBE_UNUSED)
            observed = probe->retry->result;
#endif
        if (observed == PROBE_ERROR)
            return false;
        if (observed == PROBE_HIT) {
            if (!join_chunk(next, &plans[next].chunks[1], &bands[next].transfer[1]))
                return false;
            continue;
        }
#endif
        if (next < PIPE_BANDS && !finish_band(next, &plans[next], &bands[next]))
            return false;
    }
    return true;
}

#ifdef Q8_PI_PIPE_TILE
static bool pipe_tile_ok(const reduce_ticks *t, bool overlap)
{
    bool work_done = t->launches == TILES && t->reads == TILES && t->early == (overlap ? TILES - 1 : 0);
#ifdef Q8_PI_PIPE_TILE_LEAN
    return work_done;
#else
    return work_done &&
           t->total == t->setup + t->sp_in + t->run_wait + t->sp_out + t->reduce + t->probe + t->winner;
#endif
}
#endif

static void pipe_report_band(unsigned pass, unsigned band, const pipe_plan *plan, const pipe_band *t)
{
    REPORT("Q8PIPE,BAND,pass=%u,band=%u,slot=%u,chunks=%u,first_part=%u,"
           "compute_lo=%lu,compute_hi=%lu,"
#ifndef Q8_PI_PIPE_TILE_LEAN
           "sp_in=%lu,run_wait=%lu,sp_out=%lu,reduce=%lu,"
#endif
           "winner=%d\n",
           pass, band, band % 2, plan->count, plan->chunks[0].part,
           (unsigned long)t->compute.start, (unsigned long)t->compute.end,
#ifndef Q8_PI_PIPE_TILE_LEAN
           (unsigned long)t->compute.sp_in, (unsigned long)t->compute.run_wait,
           (unsigned long)t->compute.sp_out, (unsigned long)t->compute.reduce,
#endif
           t->winner);
#ifdef Q8_PI_PIPE_TILE
    const reduce_ticks *ticks = &t->compute;
    REPORT("Q8PIPE,TILE,pass=%u,band=%u,"
#ifndef Q8_PI_PIPE_TILE_LEAN
           "setup=%lu,probe=%lu,winner_count=%lu,"
#endif
           "launches=%u,reads=%u,early=%u,fill=%d,drain=%d\n",
           pass, band,
#ifndef Q8_PI_PIPE_TILE_LEAN
           (unsigned long)ticks->setup, (unsigned long)ticks->probe, (unsigned long)ticks->winner,
#endif
           ticks->launches, ticks->reads, ticks->early,
           ticks->reads > 0, ticks->reads == TILES);
#endif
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
