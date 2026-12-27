/* Two ROM payloads, two coherent RDRAM slots, and one polling-only reducer. */
enum {
#if defined(Q8_PI_PIPE_FULL_HEAD)
    PIPE_BANDS = 250,
#elif defined(Q8_PI_PIPE_PERIOD)
    PIPE_BANDS = 64,
#else
    PIPE_BANDS = 8,
#endif
    PIPE_PAGE = 0x20000, PIPE_OFFSET = 0x80000,
    PIPE_SCALAR_BYTES = TILES * TILE_SCALES * 2, PIPE_CODE_BYTES = TILES * TILE_CODES,
    PIPE_BYTES = PIPE_CODE_BYTES + PIPE_SCALAR_BYTES, PIPE_GUARD = 16,
};

typedef struct {
    uint8_t codes[PIPE_CODE_BYTES];
    uint16_t scales[TILES * TILE_SCALES];
} pipe_payload;

typedef struct {
    uint8_t head[PIPE_GUARD];
    _Alignas(2048) pipe_payload payload;
    uint8_t tail[PIPE_GUARD];
} pipe_slot;

typedef struct {
    uint32_t launch_lo, launch_hi, len_lo, join_lo, join_hi, join_status;
} pipe_transfer;

typedef struct {
#ifdef Q8_PI_PIPE_DENSE
    pipe_transfer transfer[2];
#else
    pipe_transfer transfer[1];
#endif
    reduce_ticks compute;
    int winner;
} pipe_band;

_Static_assert(sizeof(pipe_payload) == 104448, "one contiguous PI read");
_Static_assert(offsetof(pipe_payload, scales) == 98304, "scale plane");
_Static_assert(PIPE_BYTES < PIPE_PAGE && PIPE_OFFSET % PIPE_PAGE == 0, "cart page");
_Static_assert(offsetof(pipe_slot, payload) % 2048 == 0, "PI destination alignment");

#ifndef Q8_PI_PIPE_TUNED
static pipe_slot pipe_slots[2];
#endif
static float pipe_logits[PIPE_BANDS][ROWS];
#ifdef Q8_PI_PIPE_TUNED
/* Keep the linked PI destinations at the boot-control addresses. */
#ifdef Q8_PI_PIPE_CHECKPOINT
__attribute__((section(".q8_pi_slots")))
#endif
static pipe_slot pipe_slots[2];
#endif
static float pipe_expected[2][ROWS];

static unsigned pipe_cart_offset(unsigned band)
{
#ifdef Q8_PI_PIPE_DENSE
    return PIPE_OFFSET + band * PIPE_BYTES;
#else
    return PIPE_OFFSET + band % 2 * PIPE_PAGE;
#endif
}

#ifdef __mips__
#define PIPE_PI_REG(off) (*(volatile uint32_t *)(0xa4600000u + (off)))
#ifdef Q8_PI_PIPE_TUNED
#include "q8_pi_pipe_mode6.inc"
#endif
#else
#if defined(Q8_PI_PIPE_FULL_HEAD)
#ifndef PIPE_HOST_ROM
#define PIPE_HOST_ROM "obj/q8_pi_pipe_full_head.bin"
#endif
static pipe_payload host_rom[PIPE_BANDS];
#elif defined(Q8_PI_PIPE_PERIOD)
#define PIPE_HOST_ROM "obj/q8_pi_pipe_period.bin"
static pipe_payload host_rom[PIPE_BANDS];
#elif defined(Q8_PI_PIPE_DENSE)
#define PIPE_HOST_ROM "obj/q8_pi_pipe_dense.bin"
static pipe_payload host_rom[PIPE_BANDS];
#else
#define PIPE_HOST_ROM "obj/q8_pi_pipe.bin"
static pipe_payload host_rom[2];
#endif
static int host_pending = -1;

static bool read_host_rom(void)
{
    FILE *file = fopen(PIPE_HOST_ROM, "rb");
    if (!file)
        return false;
    bool ok = true;
    for (unsigned band = 0; band < sizeof(host_rom) / sizeof(host_rom[0]) && ok; ++band) {
        pipe_payload *payload = &host_rom[band];
        ok = fseek(file, pipe_cart_offset(band) - PIPE_OFFSET, SEEK_SET) == 0 &&
             fread(payload, 1, sizeof(*payload), file) == sizeof(*payload);
        for (unsigned i = 0; i < TILES * TILE_SCALES; ++i) {
            const unsigned char *bytes = (const unsigned char *)&payload->scales[i];
            payload->scales[i] = (uint16_t)(bytes[0] << 8 | bytes[1]);
        }
    }
    return fclose(file) == 0 && ok;
}
#endif

#ifdef Q8_FULL_PACKET
typedef int (*pipe_packet_reducer)(const pipe_payload *, float *, reduce_ticks *,
                                   unsigned, pipe_checkpoint *);

#ifdef __mips__
#define PIPE_PACKET_SECTION(name) __attribute__((section(".q8_full_packet." #name)))
#else
#define PIPE_PACKET_SECTION(name)
#endif
#ifdef Q8_PACKET_PATH
#define PIPE_PACKET_PATH_ARG(path) , path
#else
#define PIPE_PACKET_PATH_ARG(path)
#endif
#define PIPE_PACKET_REDUCER(name, mode, path)                                        \
static __attribute__((noinline)) PIPE_PACKET_SECTION(name)                  \
int name(const pipe_payload *payload, float *logits, reduce_ticks *ticks,             \
         unsigned after_tile, pipe_checkpoint *checkpoint)                          \
{                                                                                   \
    return run_reduce_band(mode, payload->scales, NULL, payload->codes, logits,       \
                           ticks, after_tile, checkpoint PIPE_PACKET_PATH_ARG(path), true, true SCOPE_TILE_ARG(NULL)); \
}
#ifndef Q8_PACKET_RETRY
PIPE_PACKET_REDUCER(run_pipe_slices, REDUCE_POS, PIPE_PROBE_SINGLE)
#endif
PIPE_PACKET_REDUCER(run_pipe_packet, REDUCE_PACKET, PIPE_PROBE_RETURN)
#ifdef Q8_PACKET_PATH
PIPE_PACKET_REDUCER(run_pipe_fast, REDUCE_PACKET, PIPE_PROBE_SINGLE)
PIPE_PACKET_REDUCER(run_pipe_deferred, REDUCE_PACKET, PIPE_PROBE_DEFERRED)
#endif
#ifdef Q8_PACKET_SCOPE
typedef int (*pipe_scope_reducer)(const pipe_payload *, float *, reduce_ticks *,
                                  unsigned, pipe_checkpoint *, scope_tile *);
#define PIPE_SCOPE_REDUCER(name, path)                                               \
static __attribute__((noinline)) PIPE_PACKET_SECTION(name)                           \
int name(const pipe_payload *payload, float *logits, reduce_ticks *ticks,             \
         unsigned after_tile, pipe_checkpoint *checkpoint, scope_tile *samples)      \
{                                                                                    \
    return run_reduce_band(REDUCE_PACKET, payload->scales, NULL, payload->codes,       \
                           logits, ticks, after_tile, checkpoint, path, true, true,  \
                           samples);                                                 \
}
PIPE_SCOPE_REDUCER(run_scope_fast, PIPE_PROBE_SINGLE)
PIPE_SCOPE_REDUCER(run_scope_return, PIPE_PROBE_RETURN)
#undef PIPE_SCOPE_REDUCER
#endif
#undef PIPE_PACKET_REDUCER
#undef PIPE_PACKET_PATH_ARG
#undef PIPE_PACKET_SECTION
#else
#ifdef Q8_PI_PIPE_TILE_CLEAR
__attribute__((section(".q8_pi_reduce_clear")))
#endif
static __attribute__((noinline))
int run_pipe_reduce(const pipe_payload *payload, float logits[ROWS], reduce_ticks *ticks
#ifdef Q8_PI_PIPE_CHECKPOINT
                    , unsigned after_tile, pipe_checkpoint *checkpoint
#endif
#ifdef Q8_PI_PIPE_TILE
                    , bool overlap
#endif
#ifdef Q8_PI_PIPE_RESIDENT
                    , bool resident
#endif
                    )
{
    return run_reduce_band(REDUCE_POS, payload->scales, NULL, payload->codes, logits, ticks
#ifdef Q8_PI_PIPE_CHECKPOINT
                           , after_tile, checkpoint
#endif
#ifdef Q8_PI_PIPE_TILE
                           , overlap
#endif
#ifdef Q8_PI_PIPE_RESIDENT
                           , resident
#endif
                           );
}

#endif

static inline __attribute__((always_inline))
bool pipe_launch(unsigned band, unsigned offset, unsigned size, bool first, pipe_transfer *trace
#ifdef Q8_PI_PIPE_CHECKPOINT
                 , bool known_idle
#endif
                 )
{
    unsigned slot = band % 2;
    trace->launch_lo = count_read();
#ifdef __mips__
#ifdef Q8_PI_PIPE_CHECKPOINT
    if (!known_idle && (*PI_STATUS & 7u))
#else
    if (*PI_STATUS & 7u)
#endif
        return false;
    pipe_payload *payload = &pipe_slots[slot].payload;
    /* The RSP consumes codes directly from RDRAM. Only the CPU's scale
     * plane can acquire cache lines between otherwise identical PI fills. */
    if (first)
        data_cache_hit_invalidate(payload->scales, sizeof(payload->scales));
    *PI_DRAM_ADDR = ((uintptr_t)payload + offset) & 0x1fffffffu;
    *PI_CART_ADDR = 0x10000000u + pipe_cart_offset(band) + offset;
    MEMORY_BARRIER();
    trace->len_lo = count_read();
    *PI_WR_LEN = size - 1;
    MEMORY_BARRIER();
#else
#ifdef Q8_PI_PIPE_CHECKPOINT
    (void)known_idle;
#endif
    if (host_pending != -1)
        return false;
    (void)slot;
    (void)offset;
    (void)size;
    (void)first;
    host_pending = (int)band;
#endif
    trace->launch_hi = count_read();
    return true;
}

static inline __attribute__((always_inline))
bool pipe_join(unsigned band, unsigned offset, unsigned size, pipe_transfer *trace)
{
    trace->join_lo = count_read();
#ifdef __mips__
    (void)band;
    (void)offset;
    (void)size;
    uint32_t status = *PI_STATUS;
    trace->join_status = status;
    while (status & 3u) {
        if ((uint32_t)(count_read() - trace->join_lo) > TICKS_FROM_MS(250))
            break;
        status = *PI_STATUS;
    }
    bool ok = !(status & 7u);
    *PI_STATUS = ok ? 2 : 3;
    MEMORY_BARRIER();
    if (!ok)
        return false;
#else
    unsigned slot = band % 2;
    if (host_pending != (int)band)
        return false;
    const unsigned index = band % (sizeof(host_rom) / sizeof(host_rom[0]));
    memcpy((uint8_t *)&pipe_slots[slot].payload + offset,
           (const uint8_t *)&host_rom[index] + offset, size);
    host_pending = -1;
#endif
    trace->join_hi = count_read();
    return true;
}

static unsigned check_pipe_slot(unsigned slot, bool generate_reference)
{
    static const uint16_t levels[] = {0x1735, 0x1a71, 0x2457, 0x2945, 0x2b35};
    uint32_t seed = slot ? 0x9293c811u : 0x50524131u;
    pipe_payload *payload = &pipe_slots[slot].payload;
    unsigned errors = 0;
    for (unsigned r = 0; r < ROWS; ++r) {
        float logit = 0;
        for (unsigned b = 0; b < BLOCKS; ++b) {
            unsigned tile = r / LANES * (BLOCKS / SLAB) + b / SLAB;
            unsigned group = b % SLAB;
            unsigned lane = r % LANES;
            uint16_t half = levels[(r * 3 + b + slot) % (sizeof(levels) / sizeof(levels[0]))];
            if (!generate_reference)
                errors += payload->scales[tile * TILE_SCALES + group * LANES + lane] != half;
            int32_t dot = 0;
            for (unsigned c = 0; c < BLOCK; ++c) {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                int code = (int)(seed >> 24) - 128;
                dot += widened[b][c] * code;
                if (!generate_reference) {
                    uint8_t actual = payload->codes[tile * TILE_CODES +
                                                    (group * BLOCK + c) * LANES + lane];
                    errors += actual != (uint8_t)code;
                }
            }
            logit += dot * (active_scale[b] * fp16_scale(half));
        }
        if (generate_reference)
            pipe_expected[slot][r] = logit;
    }
    if (!generate_reference)
        for (unsigned i = 0; i < PIPE_GUARD; ++i) {
            errors += pipe_slots[slot].head[i] != 0xa5u;
            errors += pipe_slots[slot].tail[i] != 0xa5u;
        }
    return errors;
}

static unsigned check_pipe_logits(const pipe_band bands[PIPE_BANDS])
{
    unsigned errors = 0;
    for (unsigned band = 0; band < PIPE_BANDS; ++band) {
        const float *expected = pipe_expected[band % 2];
        unsigned best = 0;
        for (unsigned row = 0; row < ROWS; ++row) {
            if (expected[row] > expected[best])
                best = row;
            errors += float_bits(pipe_logits[band][row]) != float_bits(expected[row]);
        }
        errors += bands[band].winner != (int)best;
    }
    return errors;
}

#ifdef Q8_PI_PIPE_FULL_HEAD
/* Each local winner is already the earliest row in its band. Ascending
 * band order and a strict compare preserve the earliest global token. */
static __attribute__((noinline))
unsigned pipe_global_winner(const pipe_band bands[PIPE_BANDS], float *value)
{
    unsigned best = (unsigned)bands[0].winner;
    float best_value = pipe_logits[0][best];
    for (unsigned band = 1; band < PIPE_BANDS; ++band) {
        unsigned row = (unsigned)bands[band].winner;
        float logit = pipe_logits[band][row];
        if (logit > best_value) {
            best = band * ROWS + row;
            best_value = logit;
        }
    }
    *value = best_value;
    return best;
}

static bool check_pipe_global(unsigned winner, float value, unsigned *ties)
{
    unsigned best = 0;
    float best_value = pipe_expected[0][0];
    *ties = 0;
    for (unsigned token = 1; token < PIPE_BANDS * ROWS; ++token) {
        float expected = pipe_expected[(token / ROWS) % 2][token % ROWS];
        if (expected > best_value) {
            best = token;
            best_value = expected;
        }
    }
    for (unsigned band = 0; band < PIPE_BANDS; ++band)
        for (unsigned row = 0; row < ROWS; ++row)
            *ties += pipe_expected[band % 2][row] == best_value;
    return winner == best && float_bits(value) == float_bits(best_value) && *ties > 1;
}
#endif

#ifdef Q8_PI_PIPE_DENSE
#include "q8_pi_pipe_dense.inc"
#else
static __attribute__((noinline)) bool launch_whole(unsigned band, pipe_band *trace)
{
    return pipe_launch(band, 0, PIPE_BYTES, true, &trace->transfer[0]);
}

static __attribute__((noinline)) bool join_whole(unsigned band, pipe_band *trace)
{
    return pipe_join(band, 0, PIPE_BYTES, &trace->transfer[0]);
}

static __attribute__((noinline)) bool run_pipe(bool overlap, pipe_band bands[PIPE_BANDS])
{
    if (!launch_whole(0, &bands[0]) || !join_whole(0, &bands[0]))
        return false;
    for (unsigned band = 0; band < PIPE_BANDS; ++band) {
        bool next = band + 1 < PIPE_BANDS;
        if (next && overlap && !launch_whole(band + 1, &bands[band + 1]))
            return false;
        bands[band].winner = run_pipe_reduce(&pipe_slots[band % 2].payload,
                                            pipe_logits[band], &bands[band].compute);
        if (next && !overlap && !launch_whole(band + 1, &bands[band + 1]))
            return false;
        if (next && !join_whole(band + 1, &bands[band + 1]))
            return false;
    }
    return true;
}
#endif

#ifdef Q8_PI_PIPE_SD_MIXED
#include "q8_pi_sd_mixed.inc"
#endif

#ifdef Q8_PACKET_SCOPE
#include "q8_packet_scope.inc"
#endif

static void timed_head_band(void)
{
#ifdef __mips__
#ifdef Q8_PI_PIPE_TUNED
    if (!pipe_profile_init()) {
        ++mismatches;
        REPORT("Q8PIPE,END,pass=0,reason=profile_init\n");
        return;
    }
#endif
#ifndef Q8_PI_PIPE_RESIDENT
    rsp_load(&rsp_wfmt_q8_pre);
#endif
    break_flag = SP_WSTATUS_CLEAR_INTR_BREAK;
    uint32_t prep_start = count_read();
#endif
    quantize_activations();
#ifdef __mips__
#ifndef Q8_PI_PIPE_RESIDENT
    data_cache_hit_writeback(widened, sizeof(widened));
#endif
    uint32_t prep_end = count_read();
    REPORT("Q8PIPE,PREP,start=%lu,end=%lu,total=%lu\n", (unsigned long)prep_start,
           (unsigned long)prep_end, (unsigned long)(prep_end - prep_start));
    REPORT("Q8PIPE,BOARD,cart_a=0x%08x,cart_b=0x%08x,bytes=%u,scale_offset=%u,"
           "slot_a=0x%08lx,slot_b=0x%08lx,lat=%lu,pwd=%lu,pgs=%lu,rls=%lu\n",
           0x10000000u + pipe_cart_offset(0), 0x10000000u + pipe_cart_offset(1),
           PIPE_BYTES, PIPE_CODE_BYTES,
           (unsigned long)((uintptr_t)&pipe_slots[0].payload & 0x1fffffffu),
           (unsigned long)((uintptr_t)&pipe_slots[1].payload & 0x1fffffffu),
           (unsigned long)PIPE_PI_REG(0x14), (unsigned long)PIPE_PI_REG(0x18),
           (unsigned long)PIPE_PI_REG(0x1c), (unsigned long)PIPE_PI_REG(0x20));
#else
    if (!read_host_rom()) {
        ++mismatches;
        REPORT("Q8PIPE,END,pass=0,reason=host_fixture\n");
        return;
    }
#endif
    check_pipe_slot(0, true);
    check_pipe_slot(1, true);
#ifdef Q8_PACKET_SCOPE
    run_packet_scope();
    return;
#endif
#ifdef Q8_PI_PIPE_SD_MIXED
    REPORT("MIX,PLAN,arms=serial0/overlap1/overlap2/serial3,jobs=33,poll_us=50,control=0x0b\n");
#ifdef __mips__
    const char *reason = mixed_init();
    if (reason)
        REPORT("MIX,UNSUPPORTED,reason=%s\n", reason);
    else
        for (unsigned i = 0; i < MIX_WINDOWS; ++i)
            REPORT("MIX,WINDOW,index=%u,file_sector=%u,lba=%lu,cart=0x%08lx,sectors=%u\n",
                   i, mixed_offsets[i], (unsigned long)mixed_lba[i],
                   (unsigned long)mixed_cart[i], MIX_SECTORS);
#else
    const bool fixture = mixed_host_plan();
    mismatches += !fixture;
    REPORT("MIX,HOST_PLAN,windows=3,jobs=33,sectors=7344,ok=%d\n", fixture);
    REPORT("MIX,UNSUPPORTED,reason=host_fixture\n");
#endif
#endif
#ifdef Q8_PI_PIPE_DENSE
    REPORT("Q8PIPE,LAYOUT,base=0x%x,stride=%u,bands=%u,page=%u\n",
           0x10000000u + PIPE_OFFSET, PIPE_BYTES, PIPE_BANDS, PIPE_PAGE);
#endif
#ifdef Q8_PI_PIPE_TILE
#if defined(Q8_PACKET_PATH)
    REPORT("Q8PIPE,TILE_PLAN,order=f/c/e/e/c/f,"
#elif defined(Q8_PACKET_RETRY)
    REPORT("Q8PIPE,TILE_PLAN,order=c/d/e/e/d/c,"
#elif defined(Q8_PACKET_FIXED)
    REPORT("Q8PIPE,TILE_PLAN,order=c/d/p/p/d/c,"
#elif defined(Q8_FULL_PACKET)
    REPORT("Q8PIPE,TILE_PLAN,order=a/b/c/c/b/a,"
#elif defined(Q8_PI_PIPE_RESIDENT) && defined(Q8_PI_PIPE_FULL_HEAD)
    REPORT("Q8PIPE,TILE_PLAN,order=retimed/adjusted/adjusted/retimed,"
#elif defined(Q8_PI_PIPE_RESIDENT)
    REPORT("Q8PIPE,TILE_PLAN,order=retimed/resident/adjusted/adjusted/resident/retimed,"
#elif defined(Q8_PI_PIPE_SD_MIXED)
    REPORT("Q8PIPE,TILE_PLAN,order=retimed/retimed/retimed/retimed,"
#elif defined(Q8_PI_PIPE_FULL_HEAD)
    REPORT("Q8PIPE,TILE_PLAN,order=serial/retimed/retimed/serial,"
#else
    REPORT("Q8PIPE,TILE_PLAN,order=serial/tile/retimed/retimed/tile/serial,"
#endif
           "tiles=48,inputs=512/2048,output=256,dmem=0/512/2560,scratch=1\n");
#ifdef Q8_PI_PIPE_TILE_LEAN
    REPORT("Q8PIPE,TIMING,scope=band,stages=absent\n");
#endif
#ifdef Q8_PI_PIPE_RESIDENT
    REPORT("Q8PIPE,RESIDENT_PLAN,preload=1536,inputs=2048,output=256,dmem=0/1536/3584,pc=0/8/16\n");
#endif
#if defined(Q8_PACKET_PATH)
    REPORT("Q8PIPE,PATH_PLAN,order=f/c/e/e/c/f,f=fast_control,c=retry_control,e=fast_primary_retry\n");
#elif defined(Q8_PACKET_RETRY)
    REPORT("Q8PIPE,RETRY_PLAN,order=c/d/e/e/d/c,c=control,d=alternate_single,e=primary_retry\n");
#elif defined(Q8_PACKET_FIXED)
    REPORT("Q8PIPE,FIXED_PLAN,order=c/d/p/p/d/c,c=control,d=alternate_single,p=primary\n");
#elif defined(Q8_FULL_PACKET)
    REPORT("Q8PIPE,PACKET_PLAN,order=a/b/c/c/b/a,a=slices_adjusted,b=biased_adjusted,c=biased_retimed\n");
#endif
#if defined(Q8_PACKET_FIXED)
    static const uint8_t *const order[] = {
        packet_retimed_tile, packet_fixed_alternate_single, packet_fixed_primary,
        packet_fixed_primary, packet_fixed_alternate_single, packet_retimed_tile,
    };
#else
    static const enum pipe_tile_arm order[] = {
#if defined(Q8_PACKET_PATH)
        PIPE_TILE_PACKET_RETIMED, PIPE_TILE_PACKET_RETIMED, PIPE_TILE_PACKET_RETRY,
        PIPE_TILE_PACKET_RETRY, PIPE_TILE_PACKET_RETIMED, PIPE_TILE_PACKET_RETIMED,
#elif defined(Q8_PACKET_RETRY)
        PIPE_TILE_PACKET_RETIMED, PIPE_TILE_PACKET_ALTERNATE, PIPE_TILE_PACKET_RETRY,
        PIPE_TILE_PACKET_RETRY, PIPE_TILE_PACKET_ALTERNATE, PIPE_TILE_PACKET_RETIMED,
#elif defined(Q8_FULL_PACKET)
        PIPE_TILE_ADJUSTED, PIPE_TILE_ADJUSTED, PIPE_TILE_PACKET_RETIMED,
        PIPE_TILE_PACKET_RETIMED, PIPE_TILE_ADJUSTED, PIPE_TILE_ADJUSTED,
#elif defined(Q8_PI_PIPE_RESIDENT) && defined(Q8_PI_PIPE_FULL_HEAD)
        PIPE_TILE_RETIMED, PIPE_TILE_ADJUSTED, PIPE_TILE_ADJUSTED, PIPE_TILE_RETIMED,
#elif defined(Q8_PI_PIPE_RESIDENT)
        PIPE_TILE_RETIMED, PIPE_TILE_RESIDENT, PIPE_TILE_ADJUSTED,
        PIPE_TILE_ADJUSTED, PIPE_TILE_RESIDENT, PIPE_TILE_RETIMED,
#elif defined(Q8_PI_PIPE_SD_MIXED)
        PIPE_TILE_RETIMED, PIPE_TILE_RETIMED, PIPE_TILE_RETIMED, PIPE_TILE_RETIMED,
#elif defined(Q8_PI_PIPE_FULL_HEAD)
        PIPE_TILE_SERIAL, PIPE_TILE_RETIMED, PIPE_TILE_RETIMED, PIPE_TILE_SERIAL,
#else
        PIPE_TILE_SERIAL, PIPE_TILE_ORIGINAL, PIPE_TILE_RETIMED,
        PIPE_TILE_RETIMED, PIPE_TILE_ORIGINAL, PIPE_TILE_SERIAL,
#endif
    };
#endif
#else
    static const bool order[] = {false, true, true, false};
#endif
#ifdef Q8_PI_PIPE_SD_MIXED
    unsigned mixed_cases = 0;
#endif
    for (unsigned pass = 0; pass < sizeof(order) / sizeof(order[0]); ++pass) {
#ifdef Q8_PI_PIPE_DENSE
#ifdef Q8_PI_PIPE_CHECKPOINT
#ifdef Q8_PI_PIPE_TILE
#ifdef Q8_FULL_PACKET
#if defined(Q8_PACKET_PATH)
        static const char *const packet_modes[] = {"f", "c", "e", "e", "c", "f"};
        static const pipe_packet_reducer reducers[] = {
            run_pipe_fast, run_pipe_packet, run_pipe_deferred,
            run_pipe_deferred, run_pipe_packet, run_pipe_fast,
        };
#elif defined(Q8_PACKET_RETRY)
        static const char *const packet_modes[] = {"c", "d", "e", "e", "d", "c"};
#else
#ifdef Q8_PACKET_FIXED
        static const char *const packet_modes[] = {"c", "d", "p", "p", "d", "c"};
#else
        static const char *const packet_modes[] = {"a", "b", "c", "c", "b", "a"};
#endif
        /* Keep the cold slices dispatch and its linked placement. */
        const bool packet = packet_modes[pass][0] != 'a';
#endif
        const char *mode = packet_modes[pass];
        const bool resident = true;
#else
        static const char *const modes[] = {
            "serial", "tile", "retimed",
#ifdef Q8_PI_PIPE_RESIDENT
            "resident", "adjusted",
#endif
        };
#ifdef Q8_PI_PIPE_RESIDENT
        const bool resident = order[pass] != PIPE_TILE_RETIMED;
#endif
        const char *mode = modes[order[pass]];
#endif
#else
        const char *mode = order[pass] ? "checkpoint" : "larger_first";
#endif
#ifdef Q8_PI_PIPE_FULL_HEAD
        static pipe_plan plans[PIPE_BANDS];
        static pipe_checkpoint checkpoints[PIPE_BANDS];
        memset(checkpoints, 0, sizeof(checkpoints));
#ifdef Q8_PACKET_RETRY
        static pipe_checkpoint retries[PIPE_BANDS];
        memset(retries, 0, sizeof(retries));
#endif
#else
        pipe_plan plans[PIPE_BANDS];
        pipe_checkpoint checkpoints[PIPE_BANDS] = {0};
#endif
        build_pipe_plan(true, plans);
#ifdef Q8_PACKET_FIXED
        /* Reserve the original .8 caller frame slot during cold setup. */
        const uint8_t *volatile schedule = order[pass];
        build_pipe_checkpoints(plans, checkpoints, schedule);
#elif defined(Q8_PI_PIPE_TILE)
        build_pipe_checkpoints(plans, checkpoints,
#ifdef Q8_PACKET_RETRY
                               retries,
#endif
                               order[pass]);
#else
        if (order[pass])
            build_pipe_checkpoints(plans, checkpoints);
#endif
#else
        const char *mode = order[pass] ? "larger_first" : "file_order";
        pipe_plan plans[PIPE_BANDS];
        build_pipe_plan(order[pass], plans);
#endif
#else
        const char *mode = order[pass] ? "overlap" : "serial";
#endif
#ifdef Q8_PI_PIPE_FULL_HEAD
        static pipe_band bands[PIPE_BANDS];
        memset(bands, 0, sizeof(bands));
#else
        pipe_band bands[PIPE_BANDS] = {0};
#endif
        memset(pipe_slots, 0xa5, sizeof(pipe_slots));
#ifdef __mips__
        data_cache_hit_writeback_invalidate(pipe_slots, sizeof(pipe_slots));
#ifdef Q8_PI_PIPE_RESIDENT
        const uint32_t kernel_lo = count_read();
#if defined(Q8_PACKET_RETRY)
        rsp_load(&rsp_wfmt_q8_full_packet);
#elif defined(Q8_FULL_PACKET)
        rsp_load(packet ? &rsp_wfmt_q8_full_packet : &rsp_wfmt_q8_full_slices);
#else
        rsp_load(resident ? &rsp_q8_resident : &rsp_wfmt_q8_pre);
#endif
        const uint32_t kernel_hi = count_read();
        const uint32_t act_lo = count_read();
        data_cache_hit_writeback(widened, sizeof(widened));
        if (resident)
            rsp_load_data(widened, sizeof(widened), 0);
        const uint32_t act_hi = count_read();
#endif
#ifdef Q8_PI_PIPE_SD_MIXED
        const bool concurrent = pass == 1 || pass == 2;
        static const char *const case_names[] = {"serial0","overlap1","overlap2","serial3"};
        const char *case_name = case_names[pass];
        mix_case mixed = {0};
        if (mixed_usable && !mixed_prefill(case_name)) {
            ++mismatches;
            break;
        }
#endif
        bool pi_irq = (*(volatile uint32_t *)0xa430000cu & 0x10u) != 0;
        set_PI_interrupt(0);
#ifdef Q8_PI_PIPE_TUNED
        pipe_profile profile = {0};
#ifdef Q8_PI_PIPE_SD_MIXED
        profile.data = t64_pi_read();
        bool armed = !mixed_usable || (pipe_profile_enter(&profile) && mixed_begin(&mixed, concurrent));
#else
        bool armed = pipe_profile_enter(&profile);
#endif
#endif
        unsigned vi_in = *(volatile uint32_t *)0xa4400010u & 0x3ffu;
#elif defined(Q8_PI_PIPE_RESIDENT)
        if (resident)
            memcpy(resident_widened, widened, sizeof(widened));
#endif
#if !defined(__mips__) || !defined(Q8_PI_PIPE_TUNED)
        bool armed = true;
#endif
#ifdef Q8_PI_PIPE_CHECKPOINT
        bool ok = armed && run_pipe(plans, bands, checkpoints
#if defined(Q8_PACKET_PATH)
                                    , reducers[pass]
#elif defined(Q8_PACKET_RETRY)
                                    , run_pipe_packet
#elif defined(Q8_FULL_PACKET)
                                    , packet ? run_pipe_packet : run_pipe_slices
#else
#ifdef Q8_PI_PIPE_TILE
                                    , order[pass] != PIPE_TILE_SERIAL
#endif
#ifdef Q8_PI_PIPE_RESIDENT
                                    , resident
#endif
#endif
                                    );
#elif defined(Q8_PI_PIPE_DENSE)
        bool ok = armed && run_pipe(plans, bands);
#else
        bool ok = armed && run_pipe(order[pass], bands);
#endif
        uint32_t end = count_read();
#ifdef __mips__
        unsigned vi_out = *(volatile uint32_t *)0xa4400010u & 0x3ffu;
#endif
#ifdef Q8_PI_PIPE_FULL_HEAD
        unsigned global = 0;
        float global_value = 0;
        uint32_t global_lo = 0, global_hi = 0;
        if (ok) {
            global_lo = count_read();
            global = pipe_global_winner(bands, &global_value);
            global_hi = count_read();
        }
#endif
#ifdef __mips__
        uint32_t sp_status = *SP_STATUS;
        uint32_t pi_status = *PI_STATUS;
        if (pi_status & 7u) {
            *PI_STATUS = 3;
            MEMORY_BARRIER();
        }
#ifdef Q8_PI_PIPE_TUNED
#ifdef Q8_PI_PIPE_SD_MIXED
        if (mixed_usable) {
            ok = mixed_end(&mixed, ok);
            profile.fast_end = mixed.fast;
            profile.fast_sampled = mixed.fast_sampled;
        }
#endif
        bool restored = pipe_profile_leave(&profile);
        if (!restored)
            pipe_profile_recover();
        /* There is no safe cart I/O if even the local timing readback
         * failed after recovery. Do not report through USB in that case. */
        while (t64_pi_read() != profile_boot)
            pipe_profile_recover();
        bool profile_ok = armed && restored &&
#ifdef Q8_PI_PIPE_SD_MIXED
                          (!mixed_usable || (profile.fast_end >> 16) == 0x5b06);
#else
                          (!profile_supported || (profile.fast_end >> 16) == 0x5b06);
#endif
        ok &= profile_ok;
#endif
        set_PI_interrupt(pi_irq);
#ifdef Q8_PI_PIPE_SD_MIXED
        if (mixed_usable) {
            if (ok)
                for (unsigned i = 0; i < MIX_WINDOWS; ++i) {
                    bool verified = mixed_readback(i, false, &mixed.bytes_bad[i], &mixed.guard_bad[i]);
                    REPORT("MIX,CHECK,case=%s,index=%u,bytes=%u,bad=%u,guard=%u,ok=%d\n",
                           case_name, i, MIX_BYTES, mixed.bytes_bad[i], mixed.guard_bad[i], verified);
                    ok &= verified;
                }
            mixed_report(&mixed, pass, case_name, ok);
            mixed_cases += ok;
        }
#endif
#ifdef Q8_PI_PIPE_TUNED
        REPORT("Q8PIPE,PROFILE,pass=%u,mode=%s,boot=0x%08lx,data=0x%08lx,restored=0x%08lx,"
               "fast_on=0x%08lx,fast_end=0x%08lx,fast_off=0x%08lx,ok=%d\n",
               pass, pipe_profile_mode(), (unsigned long)profile_boot,
               (unsigned long)profile.data, (unsigned long)profile.restored,
               (unsigned long)profile.fast_on, (unsigned long)profile.fast_end,
               (unsigned long)profile.fast_off, profile_ok);
#endif
        data_cache_hit_invalidate(pipe_slots, sizeof(pipe_slots));
        ok &= !(pi_status & 7u) && break_status_ok(sp_status, false) &&
              get_interrupts_state() == INTERRUPTS_ENABLED &&
              (*(volatile uint32_t *)0xa430000cu & 1u) != 0;
        REPORT("Q8PIPE,CASE,pass=%u,mode=%s,start=%lu,end=%lu,total=%lu,"
               "vi_in=%u,vi_out=%u,pi_status=0x%lx,sp_status=0x%lx,ok=%d\n",
               pass, mode, (unsigned long)bands[0].transfer[0].launch_lo, (unsigned long)end,
               (unsigned long)(end - bands[0].transfer[0].launch_lo), vi_in, vi_out,
               (unsigned long)pi_status, (unsigned long)sp_status, ok);
#ifdef Q8_PI_PIPE_RESIDENT
        REPORT("Q8PIPE,KERNEL,pass=%u,mode=%s,lo=%lu,hi=%lu,total=%lu\n",
               pass, mode, (unsigned long)kernel_lo, (unsigned long)kernel_hi,
               (unsigned long)(kernel_hi - kernel_lo));
        REPORT("Q8PIPE,ACT,pass=%u,mode=%s,lo=%lu,hi=%lu,total=%lu,writeback=%u,preload=%u\n",
               pass, mode, (unsigned long)act_lo, (unsigned long)act_hi,
               (unsigned long)(act_hi - act_lo), (unsigned)sizeof(widened),
               resident ? (unsigned)sizeof(widened) : 0);
#endif
#else
        (void)end;
#endif
#ifdef Q8_PI_PIPE_FULL_HEAD
        if (ok)
            REPORT("Q8PIPE,GLOBAL,pass=%u,lo=%lu,hi=%lu,total=%lu,winner=%u,value_bits=0x%08lx\n",
                   pass, (unsigned long)global_lo, (unsigned long)global_hi,
                   (unsigned long)(global_hi - global_lo), global,
                   (unsigned long)float_bits(global_value));
#endif
#ifdef Q8_PI_PIPE_CHECKPOINT
        for (unsigned band = 1; band < PIPE_BANDS; ++band) {
#ifdef Q8_PACKET_RETRY
            pipe_report_probe(pass, &checkpoints[band], "PROBE");
            pipe_report_probe(pass, &retries[band], "RETRY");
#else
            pipe_report_probe(pass, &checkpoints[band]);
#endif
        }
#endif
        if (!ok) {
            ++mismatches;
            break;
        }
        for (unsigned band = 0; band < PIPE_BANDS; ++band) {
            const pipe_band *t = &bands[band];
#ifdef Q8_PI_PIPE_TILE
#ifdef Q8_PACKET_FIXED
            mismatches += !pipe_tile_ok(&t->compute, true);
#else
            mismatches += !pipe_tile_ok(&t->compute, order[pass] != PIPE_TILE_SERIAL);
#endif
#endif
#ifdef Q8_PI_PIPE_DENSE
            pipe_report_band(pass, band, &plans[band], t);
#else
            const pipe_transfer *x = &t->transfer[0];
            REPORT("Q8PIPE,BAND,pass=%u,band=%u,slot=%u,launch_lo=%lu,len_lo=%lu,launch_hi=%lu,"
                   "compute_lo=%lu,compute_hi=%lu,join_lo=%lu,join_hi=%lu,wait=%lu,"
                   "join_status=0x%lx,sp_in=%lu,run_wait=%lu,sp_out=%lu,reduce=%lu,winner=%d\n",
                   pass, band, band % 2, (unsigned long)x->launch_lo, (unsigned long)x->len_lo,
                   (unsigned long)x->launch_hi, (unsigned long)t->compute.start,
                   (unsigned long)t->compute.end, (unsigned long)x->join_lo,
                   (unsigned long)x->join_hi, (unsigned long)(x->join_hi - x->join_lo),
                   (unsigned long)x->join_status, (unsigned long)t->compute.sp_in,
                   (unsigned long)t->compute.run_wait, (unsigned long)t->compute.sp_out,
                   (unsigned long)t->compute.reduce, t->winner);
#endif
        }
        unsigned bytes = check_pipe_slot(0, false) + check_pipe_slot(1, false);
        unsigned logits = check_pipe_logits(bands);
        mismatches += bytes + logits;
        REPORT("Q8PIPE,CHECK,pass=%u,mode=%s,bytes=%u,logit_bits=%u\n", pass, mode, bytes, logits);
#ifdef Q8_PI_PIPE_FULL_HEAD
        unsigned ties;
        bool global_ok = check_pipe_global(global, global_value, &ties);
        mismatches += !global_ok;
        REPORT("Q8PIPE,GLOBAL_CHECK,pass=%u,ties=%u,ok=%d\n", pass, ties, global_ok);
#endif
    }
#ifdef Q8_PI_PIPE_SD_MIXED
#ifdef __mips__
    if (mixed_mounted)
        debug_close_sdfs();
    if (mixed_release && !mixed_fw_sd(0, NULL))
        ++mismatches;
    const char *mixed_mode = mixed_usable ? "image_c" : "fallback";
#else
    const char *mixed_mode = "fallback";
#endif
    REPORT("MIX,END,mode=%s,cases=%u,errors=%u\n", mixed_mode, mixed_cases, mismatches);
#endif
#ifdef __mips__
    *SP_STATUS = SP_WSTATUS_SET_INTR_BREAK;
#endif
    REPORT("Q8PIPE,END,pass=%d,errors=%u\n", mismatches == 0, mismatches);
}
