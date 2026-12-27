/* Same-linked CPU epilogues over the existing 48-call Q8_0 projection. */
enum reducer { REDUCE_REF, REDUCE_HALF, REDUCE_POS, REDUCE_FLOAT
#ifdef Q8_FULL_PACKET
    , REDUCE_PACKET
#endif
};

#ifdef Q8_PI_PIPE_CHECKPOINT
typedef struct pipe_checkpoint pipe_checkpoint;
#ifdef Q8_PACKET_RETRY
static unsigned pipe_probe(pipe_checkpoint *checkpoint, unsigned tile);
#ifdef Q8_PACKET_PATH
enum pipe_probe_path { PIPE_PROBE_SINGLE, PIPE_PROBE_RETURN, PIPE_PROBE_DEFERRED };
static void pipe_probe_single(pipe_checkpoint *checkpoint);
static void pipe_probe_deferred(pipe_checkpoint *checkpoint, unsigned *tile);
#endif
#elif defined(Q8_PI_PIPE_TILE_LEAN)
static void pipe_probe(pipe_checkpoint *checkpoint);
#else
static void pipe_probe(pipe_checkpoint *checkpoint, uint32_t *last);
#endif
#endif

typedef struct {
#ifdef Q8_PI_PIPE_TILE_LEAN
    uint32_t start, end;
#else
    uint32_t setup, sp_in, run_wait, sp_out, reduce, winner, total;
#ifdef Q8_REDUCE_PADDED
    uint32_t start, last, end;
#endif
#ifdef Q8_PI_PIPE_TILE
    uint32_t probe;
#endif
#endif
#ifdef Q8_PI_PIPE_TILE
    unsigned launches, reads, early;
#endif
} reduce_ticks;

#ifndef Q8_PI_PIPE
_Static_assert(sizeof(q8_fp32_scales) == TILES * TILE_SCALES * 4, "binary32 scale plane size");
_Static_assert(sizeof(q8_edge_fp16) == sizeof(q8_fp16_scales), "binary16 edge plane size");
_Static_assert(sizeof(q8_edge_fp32) == sizeof(q8_fp32_scales), "binary32 edge plane size");
_Static_assert(sizeof(q8_positive_fp16) == sizeof(q8_fp16_scales), "binary16 positive plane size");
_Static_assert(sizeof(q8_positive_fp32) == sizeof(q8_fp32_scales), "binary32 positive plane size");
#endif

static uint32_t float_bits(float value)
{
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return bits;
}

/* This export format accepts finite scales. Positive/negative zero and
 * binary16 subnormals all have exact binary32 representations. */
static inline __attribute__((unused)) float finite_fp16(uint16_t half)
{
    uint32_t magnitude = half & 0x7fffu;
    uint32_t bits = (magnitude << 13) + 0x38000000u;
    if (magnitude < 0x0400u)
        bits = float_bits(magnitude * 0x1p-24f);
    bits |= (uint32_t)(half & 0x8000u) << 16;
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

/* Selected only for fixtures checked by the exporter to be positive normals. */
static inline float positive_fp16(uint16_t half)
{
    uint32_t bits = ((uint32_t)half << 13) + 0x38000000u;
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static inline float add_block(float acc, int32_t raw_sum, float xs, float ws)
{
    float scale = xs * ws;
    float dot = raw_sum * scale;
    return acc + dot;
}

/* Keep one arithmetic/DMA loop for the stage-timed and band-timed builds. */
#ifdef Q8_PI_PIPE_TILE_LEAN
#define REDUCE_STAGE(ticks, member, last) ((void)(last))
#else
#define REDUCE_STAGE(ticks, member, last) ((ticks)->member += split_ticks(last))
#endif

#ifdef Q8_PACKET_SCOPE
typedef struct {
    uint32_t lo, in_hi, launch_hi, reduce_hi, wait_hi, out_hi, hi;
    uint32_t pi_in, pi_out;
} scope_tile;
static const unsigned scope_tiles[] = {1, 2, 3, 7, 22, 34};

static inline uint32_t scope_pi_status(void)
{
#ifdef __mips__
    return *PI_STATUS;
#else
    return 0;
#endif
}

#define SCOPE_MARK(tile, field) do { if (tile) (tile)->field = count_read(); } while (0)
#define SCOPE_TILE_ARG(tile) , tile
#else
#define SCOPE_TILE_ARG(tile)
#endif

#ifdef Q8_PI_PIPE_TILE
#ifndef __mips__
/* Native arithmetic writes the scratch at collection, like the SP readback. */
static unsigned pending_first;
static const uint8_t *pending_codes;
#endif

static inline void launch_tile(unsigned first, const uint8_t *codes, reduce_ticks *ticks,
                               uint32_t *last
#ifdef Q8_PI_PIPE_RESIDENT
                               , bool resident
#endif
                               SCOPE_TILE_ARG(scope_tile *sample)
                               )
{
    REDUCE_STAGE(ticks, setup, last);
#ifdef __mips__
    transfer_input(first, codes
#ifdef Q8_PI_PIPE_RESIDENT
                   , resident
#endif
                   );
#else
#ifdef Q8_PI_PIPE_RESIDENT
    (void)resident;
#endif
    pending_first = first;
    pending_codes = codes;
#endif
    REDUCE_STAGE(ticks, sp_in, last);
#ifdef Q8_PACKET_SCOPE
    SCOPE_MARK(sample, in_hi);
#endif
#ifdef __mips__
#ifdef Q8_PI_PIPE_RESIDENT
    if (resident) {
        /* Each entry skips to the correct permanently resident activation slab. */
        *SP_PC = first;
        MEMORY_BARRIER();
        *SP_STATUS = SP_WSTATUS_CLEAR_HALT | SP_WSTATUS_CLEAR_BROKE | SP_WSTATUS_CLEAR_INTR_BREAK;
    } else
#endif
        __rsp_run_async(break_flag);
#endif
    REDUCE_STAGE(ticks, run_wait, last);
    ++ticks->launches;
#ifdef Q8_PACKET_SCOPE
    SCOPE_MARK(sample, launch_hi);
#endif
}

static inline void collect_tile(reduce_ticks *ticks, uint32_t *last
#ifdef Q8_PI_PIPE_RESIDENT
                                , bool resident
#endif
                                SCOPE_TILE_ARG(scope_tile *sample)
                                )
{
#ifdef __mips__
    rsp_wait();
#else
    transfer_input(pending_first, pending_codes
#ifdef Q8_PI_PIPE_RESIDENT
                   , resident
#endif
                   );
#endif
    REDUCE_STAGE(ticks, run_wait, last);
#ifdef Q8_PACKET_SCOPE
    SCOPE_MARK(sample, wait_hi);
#endif
    transfer_output(
#ifdef Q8_PI_PIPE_RESIDENT
                    resident
#endif
                    );
    REDUCE_STAGE(ticks, sp_out, last);
#ifdef Q8_PACKET_SCOPE
    SCOPE_MARK(sample, out_hi);
#endif
    ++ticks->reads;
}
#endif

#ifdef Q8_FULL_PACKET
#include "q8_packet_dot.inc"
#endif

/* Constant reducer arguments specialize the loop in the three linked
 * wrappers. The live variants name all eight accumulators so the compiler
 * can keep them in FPRs across reduction blocks and DMA calls. */
static inline __attribute__((always_inline))
int run_reduce_band(enum reducer reducer, const uint16_t *half, const float *wide,
                    const uint8_t *packed, float logits[ROWS], reduce_ticks *ticks
#ifdef Q8_PI_PIPE_CHECKPOINT
                    , unsigned after_tile, pipe_checkpoint *checkpoint
#ifdef Q8_PACKET_PATH
                    , enum pipe_probe_path path
#endif
#endif
#ifdef Q8_PI_PIPE_TILE
                    , bool overlap
#endif
#ifdef Q8_PI_PIPE_RESIDENT
                    , bool resident
#endif
                    SCOPE_TILE_ARG(scope_tile *samples)
                    )
{
#ifdef Q8_PACKET_SCOPE
    unsigned sample_index = 0;
#endif
    uint32_t start = count_read();
    uint32_t last = start;
    if (reducer == REDUCE_REF)
        memset(logits, 0, ROWS * sizeof(*logits));
#ifdef Q8_PI_PIPE_TILE
#ifdef Q8_PI_PIPE_RESIDENT
#define TILE_MODE , resident
#else
#define TILE_MODE
#endif
    launch_tile(0, packed, ticks, &last TILE_MODE SCOPE_TILE_ARG(NULL));
    collect_tile(ticks, &last TILE_MODE SCOPE_TILE_ARG(NULL));
#else
    ticks->setup = split_ticks(&last);
#endif
#if defined(Q8_FULL_PACKET) && !defined(__mips__)
    if (reducer == REDUCE_PACKET)
        issue_host_packet();
#endif
#ifdef Q8_PACKET_PATH
    unsigned deferred_tile = after_tile;
#endif
    int tile = 0;
    for (int row = 0; row < ROWS; row += LANES) {
        float live[LANES] = {0};
        for (int first = 0; first < BLOCKS; first += SLAB, ++tile) {
#ifdef Q8_PI_PIPE_TILE
            const bool next = tile + 1 < TILES;
            const unsigned next_first = first + SLAB == BLOCKS ? 0 : first + SLAB;
            const uint8_t *next_codes = &packed[(tile + 1) * TILE_CODES];
#ifdef Q8_PACKET_SCOPE
            scope_tile *sample = NULL;
            if (samples && sample_index < sizeof(scope_tiles) / sizeof(scope_tiles[0]) &&
                (unsigned)(tile + 1) == scope_tiles[sample_index]) {
                sample = &samples[sample_index++];
                sample->pi_in = scope_pi_status();
                sample->lo = count_read();
            }
#endif
            if (next && overlap) {
                launch_tile(next_first, next_codes, ticks, &last TILE_MODE SCOPE_TILE_ARG(sample));
                ++ticks->early;
            }
#else
            const uint8_t *codes = &packed[tile * TILE_CODES];
            ticks->setup += split_ticks(&last);
            transfer_input(first, codes);
            ticks->sp_in += split_ticks(&last);
            run_pre_rsp();
            ticks->run_wait += split_ticks(&last);
            transfer_output();
            ticks->sp_out += split_ticks(&last);
#endif
            for (int b = 0; b < SLAB; ++b) {
                size_t scale_base = tile * TILE_SCALES + b * LANES;
                float xs = active_scale[first + b];
                if (reducer == REDUCE_REF) {
                    for (int l = 0; l < LANES; ++l)
                        logits[row + l] = add_block(logits[row + l], unpack_sum(b, l), xs,
                                                   fp16_scale(half[scale_base + l]));
#ifdef Q8_FULL_PACKET
                } else if (reducer == REDUCE_PACKET) {
#define PACKET_LANE(lane) do {                                                   \
    float scale = xs * positive_fp16(half[scale_base + (lane)]);                  \
    live[lane] += issue_packet_dot(b, lane) * scale;                              \
} while (0)
                    PACKET_LANE(0); PACKET_LANE(1); PACKET_LANE(2); PACKET_LANE(3);
                    PACKET_LANE(4); PACKET_LANE(5); PACKET_LANE(6); PACKET_LANE(7);
#undef PACKET_LANE
#endif
                } else {
#define ACCUMULATE_LANE(lane) do {                                                \
    float ws = reducer == REDUCE_HALF ? finite_fp16(half[scale_base + (lane)])     \
             : reducer == REDUCE_POS ? positive_fp16(half[scale_base + (lane)])   \
                                    : wide[scale_base + (lane)];                \
    live[lane] = add_block(live[lane], unpack_live_sum(b, lane), xs, ws);          \
} while (0)
                    ACCUMULATE_LANE(0);
                    ACCUMULATE_LANE(1);
                    ACCUMULATE_LANE(2);
                    ACCUMULATE_LANE(3);
                    ACCUMULATE_LANE(4);
                    ACCUMULATE_LANE(5);
                    ACCUMULATE_LANE(6);
                    ACCUMULATE_LANE(7);
#undef ACCUMULATE_LANE
                }
            }
            REDUCE_STAGE(ticks, reduce, &last);
#ifdef Q8_PACKET_SCOPE
            SCOPE_MARK(sample, reduce_hi);
#endif
#ifdef Q8_PI_PIPE_CHECKPOINT
#if defined(Q8_PACKET_PATH)
            unsigned selected_tile = path == PIPE_PROBE_DEFERRED ? deferred_tile : after_tile;
            if (__builtin_expect((unsigned)(tile + 1) == selected_tile, 0)) {
#else
            if ((unsigned)(tile + 1) == after_tile) {
#endif
#if defined(Q8_PACKET_PATH)
                if (path == PIPE_PROBE_SINGLE)
                    pipe_probe_single(checkpoint);
                else if (path == PIPE_PROBE_DEFERRED)
                    pipe_probe_deferred(checkpoint, &deferred_tile);
                else
                    after_tile = pipe_probe(checkpoint, after_tile);
#elif defined(Q8_PACKET_RETRY)
                after_tile = pipe_probe(checkpoint, after_tile);
#elif defined(Q8_PI_PIPE_TILE_LEAN)
                pipe_probe(checkpoint);
#else
#ifdef Q8_PI_PIPE_TILE
                uint32_t before_probe = last;
#endif
                pipe_probe(checkpoint, &last);
#ifdef Q8_PI_PIPE_TILE
                ticks->probe += last - before_probe;
#endif
#endif
            }
#endif
#ifdef Q8_PI_PIPE_TILE
            /* No readback overwrites the scratch before its CPU reduction. */
            if (next) {
                if (!overlap)
                    launch_tile(next_first, next_codes, ticks, &last TILE_MODE SCOPE_TILE_ARG(sample));
                collect_tile(ticks, &last TILE_MODE SCOPE_TILE_ARG(sample));
#if defined(Q8_FULL_PACKET) && !defined(__mips__)
                if (reducer == REDUCE_PACKET)
                    issue_host_packet();
#endif
            }
#ifdef Q8_PACKET_SCOPE
            if (sample) {
                sample->hi = count_read();
                sample->pi_out = scope_pi_status();
            }
#endif
#endif
        }
        if (reducer != REDUCE_REF) {
            memcpy(&logits[row], live, sizeof(live));
            REDUCE_STAGE(ticks, reduce, &last);
        }
    }
#undef TILE_MODE
    int best = 0;
    for (int r = 1; r < ROWS; ++r)
        if (logits[r] > logits[best])
            best = r;
    uint32_t finish = count_read();
#ifndef Q8_PI_PIPE_TILE_LEAN
    ticks->winner = finish - last;
    ticks->total = finish - start;
#endif
#ifdef Q8_REDUCE_PADDED
    ticks->start = start;
#ifndef Q8_PI_PIPE_TILE_LEAN
    ticks->last = last;
#endif
    ticks->end = finish;
#endif
    return best;
}

#undef REDUCE_STAGE

#ifdef Q8_PI_PIPE
#include "q8_pi_pipe_bench.inc"
#else
static __attribute__((noinline))
int run_reduce_ref(const uint16_t *half, reduce_ticks *ticks)
{
    return run_reduce_band(REDUCE_REF, half, NULL, q8_lpv_weights, timed_logits, ticks);
}

static __attribute__((noinline))
int run_reduce_half(const uint16_t *half, reduce_ticks *ticks)
{
    return run_reduce_band(REDUCE_HALF, half, NULL, q8_lpv_weights, timed_logits, ticks);
}

static __attribute__((noinline))
int run_reduce_pos(const uint16_t *half, reduce_ticks *ticks)
{
    return run_reduce_band(REDUCE_POS, half, NULL, q8_lpv_weights, timed_logits, ticks);
}

static __attribute__((noinline))
int run_reduce_float(const float *wide, reduce_ticks *ticks)
{
    return run_reduce_band(REDUCE_FLOAT, NULL, wide, q8_lpv_weights, timed_logits, ticks);
}

static void check_finite_decode(void)
{
    unsigned tested = 0, positives = 0, errors = 0;
    for (unsigned h = 0; h < 65536; ++h) {
        unsigned exp = (h >> 10) & 31u;
        if (exp == 31)
            continue;
        unsigned sig = (h & 1023u) + (exp ? 1024 : 0);
        float value = ldexpf(sig, exp ? (int)exp - 25 : -24);
        if (h & 0x8000u)
            value = -value;
        errors += float_bits(finite_fp16((uint16_t)h)) != float_bits(value);
        if (h >= 0x0400u && h < 0x7c00u) {
            errors += float_bits(positive_fp16((uint16_t)h)) != float_bits(value);
            ++positives;
        }
        ++tested;
    }
    for (size_t i = 0; i < TILES * TILE_SCALES; ++i) {
        errors += float_bits(q8_fp32_scales[i]) != float_bits(finite_fp16(q8_fp16_scales[i]));
        errors += float_bits(q8_edge_fp32[i]) != float_bits(finite_fp16(q8_edge_fp16[i]));
        errors += float_bits(q8_positive_fp32[i]) != float_bits(positive_fp16(q8_positive_fp16[i]));
    }
    mismatches += errors;
    REPORT("Q8,FINITE_DECODE,patterns=%u,positive_normals=%u,export_values=%d,errors=%u\n",
           tested, positives, 3 * TILES * TILE_SCALES, errors);
}

typedef struct {
    const char *name;
    const uint16_t *half;
    const float *wide;
    bool timed;
} scale_fixture;

#if defined(__mips__) && defined(Q8_REDUCE_PADDED)
static unsigned vi_current(void)
{
    return *(volatile uint32_t *)0xa4400010u & 0x3ff;
}
#endif

static void check_reducer(enum reducer arm, unsigned pass, const scale_fixture *fixture,
                          const float *expected)
{
    static const char *const names[] = {"ref_fp16", "live_fp16", "live_pos_fp16", "live_fp32"};
    reduce_ticks t = {0};
    int best;
#if defined(__mips__) && defined(Q8_REDUCE_PADDED)
    unsigned vi_in = fixture->timed ? vi_current() : 0;
#endif
    switch (arm) {
    case REDUCE_REF: best = run_reduce_ref(fixture->half, &t); break;
    case REDUCE_HALF: best = run_reduce_half(fixture->half, &t); break;
    case REDUCE_POS: best = run_reduce_pos(fixture->half, &t); break;
    case REDUCE_FLOAT: best = run_reduce_float(fixture->wide, &t); break;
    default: abort();
    }
#if defined(__mips__) && defined(Q8_REDUCE_PADDED)
    unsigned vi_out = fixture->timed ? vi_current() : 0;
#endif
    unsigned errors = 0;
    int expected_best = 0;
    for (int r = 0; r < ROWS; ++r) {
        errors += float_bits(timed_logits[r]) != float_bits(expected[r]);
        if (expected[r] > expected[expected_best])
            expected_best = r;
    }
    errors += best != expected_best;
    mismatches += errors;
    REPORT("Q8,REDUCE_CHECK,fixture=%s,arm=%s,pass=%u,calls=%d,logits=%d,winner=%d,bit_errors=%u\n",
           fixture->name, names[arm], pass, TILES, ROWS, best, errors);
#ifdef __mips__
    if (fixture->timed) {
        REPORT("Q8,REDUCE_COUNT,arm=%s,pass=%u,band_total=%lu,setup=%lu,sp_in=%lu,run_wait=%lu,"
               "sp_out=%lu,reduce=%lu,winner=%lu\n", names[arm], pass, (unsigned long)t.total,
               (unsigned long)t.setup, (unsigned long)t.sp_in, (unsigned long)t.run_wait,
               (unsigned long)t.sp_out, (unsigned long)t.reduce, (unsigned long)t.winner);
#ifdef Q8_REDUCE_PADDED
        REPORT("Q8,REDUCE_STAMP,arm=%s,pass=%u,start=%lu,last=%lu,end=%lu,vi_in=%u,vi_out=%u\n",
               names[arm], pass, (unsigned long)t.start, (unsigned long)t.last, (unsigned long)t.end,
               vi_in, vi_out);
#endif
    }
#endif
}

#ifdef Q8_REDUCE_BREAK
static void check_break_bands(const scale_fixture *fixture)
{
    static const struct {
        enum reducer arm;
        bool interrupt_on_break;
    } order[] = {
        {REDUCE_POS, true},    {REDUCE_POS, false},
        {REDUCE_FLOAT, false}, {REDUCE_FLOAT, true},
        {REDUCE_FLOAT, true},  {REDUCE_FLOAT, false},
        {REDUCE_POS, false},   {REDUCE_POS, true},
    };
    enum { ARM_ORDER = sizeof(order) / sizeof(order[0]), ROUNDS = 3 };
    for (unsigned pass = 0; pass < ARM_ORDER * ROUNDS; ++pass) {
        unsigned i = pass % ARM_ORDER;
        bool on = order[i].interrupt_on_break;
        enum reducer arm = order[i].arm;
#ifdef __mips__
        break_flag = on ? SP_WSTATUS_SET_INTR_BREAK : SP_WSTATUS_CLEAR_INTR_BREAK;
#endif
        check_reducer(arm, pass, fixture, reference_logits);
#ifdef __mips__
        uint32_t status = *SP_STATUS;
        bool cpu_irq = get_interrupts_state() == INTERRUPTS_ENABLED;
        bool sp_irq_mask = (*(volatile uint32_t *)0xa430000cu & 1u) != 0;
        mismatches += !break_status_ok(status, on) || !cpu_irq || !sp_irq_mask;
        REPORT("Q8,BREAK_STATE,arm=%s,pass=%u,intr_break=%d,cpu_irq=%d,sp_irq_mask=%d,sp_status=0x%02lx\n",
               arm == REDUCE_POS ? "live_pos_fp16" : "live_fp32", pass, on, cpu_irq, sp_irq_mask,
               (unsigned long)status);
#else
        (void)on;
#endif
    }
}

static void restore_break(void)
{
#ifdef __mips__
    break_flag = SP_WSTATUS_SET_INTR_BREAK;
    *SP_STATUS = SP_WSTATUS_SET_INTR_BREAK;
    uint32_t status = *SP_STATUS;
    bool restored = (status & SP_STATUS_INTERRUPT_ON_BREAK) != 0;
    mismatches += !restored;
    REPORT("Q8,BREAK_RESTORE,intr_break=%d,sp_status=0x%02lx\n", restored, (unsigned long)status);
#endif
}

static void check_break_sums(void)
{
    for (unsigned on = 0; on < 2; ++on) {
#ifdef __mips__
        break_flag = on ? SP_WSTATUS_SET_INTR_BREAK : SP_WSTATUS_CLEAR_INTR_BREAK;
#endif
        unsigned before = mismatches;
        check_export();
        REPORT("Q8,BREAK_SUMS,intr_break=%u,calls=%d,sums=%d,errors=%u\n",
               on, TILES, ROWS * BLOCKS, mismatches - before);
    }
    restore_break();
}
#endif

static void reference_for_scales(const uint16_t *half, float expected[ROWS])
{
    for (int r = 0; r < ROWS; ++r) {
        expected[r] = 0;
        for (int b = 0; b < BLOCKS; ++b) {
            int tile = (r / LANES) * (BLOCKS / SLAB) + b / SLAB;
            int scale = tile * TILE_SCALES + (b % SLAB) * LANES + r % LANES;
            float s = active_scale[b] * fp16_scale(half[scale]);
            expected[r] += oracle(r, b * BLOCK) * s;
        }
    }
}

static void timed_head_band(void)
{
#ifdef __mips__
    rsp_load(&rsp_wfmt_q8_pre);
    uint32_t start = count_read();
#endif
    quantize_activations();
#ifdef __mips__
    uint32_t quantized = count_read();
    data_cache_hit_writeback(widened, sizeof(widened));
    uint32_t ready = count_read();
    REPORT("Q8,PREP_COUNT,quant=%lu,writeback=%lu,total=%lu\n",
           (unsigned long)(quantized - start), (unsigned long)(ready - quantized),
           (unsigned long)(ready - start));
#ifdef Q8_REDUCE_PADDED
    REPORT("Q8,PREP_STAMP,start=%lu,quantized=%lu,end=%lu\n",
           (unsigned long)start, (unsigned long)quantized, (unsigned long)ready);
#endif
#endif
    static const scale_fixture dyadic = {"dyadic", q8_fp16_scales, q8_fp32_scales, true};
    static const scale_fixture signed_finite = {"signed_finite", q8_edge_fp16, q8_edge_fp32, false};
    static const scale_fixture positive = {"positive_normal", q8_positive_fp16, q8_positive_fp32, false};
#ifdef Q8_REDUCE_BREAK
    check_break_bands(&dyadic);
    restore_break();
#else
    static const enum reducer order[] = {REDUCE_REF, REDUCE_HALF, REDUCE_POS, REDUCE_FLOAT,
                                         REDUCE_FLOAT, REDUCE_POS, REDUCE_HALF, REDUCE_REF};
#ifdef Q8_REDUCE_PADDED
    enum { ARM_ORDER = sizeof(order) / sizeof(order[0]), ROUNDS = 3 };
    for (unsigned i = 0; i < ARM_ORDER * ROUNDS; ++i)
        check_reducer(order[i % ARM_ORDER], i, &dyadic, reference_logits);
#else
    for (unsigned i = 0; i < sizeof(order) / sizeof(order[0]); ++i)
        check_reducer(order[i], i, &dyadic, reference_logits);
#endif
#endif

    check_finite_decode();
    float expected[ROWS];
    reference_for_scales(signed_finite.half, expected);
    check_reducer(REDUCE_REF, 0, &signed_finite, expected);
    check_reducer(REDUCE_HALF, 0, &signed_finite, expected);
    check_reducer(REDUCE_FLOAT, 0, &signed_finite, expected);
    reference_for_scales(positive.half, expected);
    for (int arm = REDUCE_REF; arm <= REDUCE_FLOAT; ++arm)
        check_reducer(arm, 0, &positive, expected);
#ifdef Q8_REDUCE_BREAK
    check_break_sums();
#else
    check_export();
#endif
}

#endif /* Q8_PI_PIPE */
