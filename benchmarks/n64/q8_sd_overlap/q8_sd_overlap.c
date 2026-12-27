#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

enum {
    SECTOR_BYTES = 512, JOB_SECTORS = 16, JOB_BYTES = JOB_SECTORS * SECTOR_BYTES,
    JOBS = 153, SD_BYTES = JOBS * JOB_BYTES, RING_SLOTS = 64, RING_USABLE = RING_SLOTS - 1,
    GATE_BANDS = 16, DOWN_BANDS = 12, BANDS = GATE_BANDS + DOWN_BANDS,
    GATE_BYTES = 52224, DOWN_BYTES = 34816,
    BACKGROUND_BYTES = 2 * 1024 * 1024, PI_LIMIT = 64 * 1024, PI_PAGE = 128 * 1024,
    CART_SCRATCH = 0x02000000, ROM_OFFSET = 0x00060000,
};
_Static_assert(SD_BYTES == GATE_BANDS * GATE_BYTES + DOWN_BANDS * DOWN_BYTES,
              "expert cuts must cover exactly the SD payload");
_Static_assert(CART_SCRATCH + SD_BYTES <= 0x03800000 && CART_SCRATCH >= 1024 * 1024,
              "scratch must clear the dedicated ROM and USB reserve");

#if defined(SDOV_EXTENT) || !defined(__mips__)
enum {
    EXTENT_SECTORS = SD_BYTES / SECTOR_BYTES, PREFILL_SECTORS = 128,
    GATE_SECTORS = GATE_BYTES / SECTOR_BYTES, DOWN_SECTORS = DOWN_BYTES / SECTOR_BYTES,
    UNIFORM_SECTORS = 204,
};

#if defined(SDOV_WINDOW) || !defined(__mips__)
enum { WINDOW_BYTES = SD_BYTES, HYBRID_PLAN = 3 };
#if !defined(SDOV_RESTART) || !defined(__mips__)
static const uint16_t hybrid_prefix[] = {
    0, 102, 358, 614, 870, 1126, 1382, 1638, 1894, 2150, 2380, EXTENT_SECTORS,
};
#endif

#ifdef SDOV_DUO
enum {
#ifdef SDOV_CHAIN
    DUO_BUNDLES = 4,
#else
    DUO_BUNDLES = 2,
#endif
    DUO_B_CART = 0x02140000,
    DUO_JOBS = sizeof(hybrid_prefix) / sizeof(hybrid_prefix[0]) - 1,
    DUO_BANDS = DUO_BUNDLES * BANDS,
};
_Static_assert(CART_SCRATCH + SD_BYTES <= DUO_B_CART &&
               DUO_B_CART + SD_BYTES <= 0x03800000 &&
               DUO_B_CART % PI_PAGE == CART_SCRATCH % PI_PAGE &&
               DUO_BUNDLES * DUO_JOBS <= RING_USABLE, "duo scratch and ring layout");

static const unsigned duo_cart[] = {CART_SCRATCH, DUO_B_CART};
#ifdef SDOV_CHAIN_DISTINCT
static const unsigned duo_window[] = {4 * SD_BYTES, 5 * SD_BYTES, 6 * SD_BYTES, 7 * SD_BYTES};
#elif defined(SDOV_GATED_LOOK)
static const unsigned duo_window[] = {2 * SD_BYTES, 3 * SD_BYTES};
#else
static const unsigned duo_window[] = {WINDOW_BYTES, 0};
#endif

#if defined(SDOV_ORDER) || (defined(SDOV_GATED_LOOK) && defined(__mips__) && !defined(SDOV_CHAIN))
static unsigned duo_order_source(unsigned ordinal, unsigned reverse)
{
    return ordinal ^ reverse;
}
#endif

typedef enum {
    DUO_DRAIN, DUO_HEAD, DUO_EARLY,
#ifdef SDOV_SLICE
    DUO_SINGLE,
#endif
} duo_policy;

#if !defined(SDOV_SLICE) || !defined(__mips__)
static bool duo_ready(duo_policy policy, unsigned head, unsigned band)
{
    switch (policy) {
    case DUO_DRAIN: return band >= BANDS;
    case DUO_HEAD: return head >= DUO_JOBS;
    case DUO_EARLY: return head >= 9;
#ifdef SDOV_SLICE
    case DUO_SINGLE: break;
#endif
    }
    return false;
}
#endif
/* Slice mode publishes only media ranges whose former bytes are retired. */
#ifdef SDOV_SLICE
enum { SLICE_PREFIX_JOBS = 6, SLICE_PREFIX_SECTORS = 1382 };

#ifdef SDOV_CHAIN
#ifdef SDOV_CHAIN_SLOTS
#ifdef SDOV_CHAIN_LENGTH
#define CHAIN_ARMS "len1_0/len2_1/len3_2/len4_3/len4_4/len3_5/len2_6/len1_7"
static const unsigned chain_lengths[] = {1, 2, 3, 4, 4, 3, 2, 1};
#elif defined(SDOV_CHAIN_PROBE)
#define CHAIN_ARMS "off0/one1/all2/all3/one4/off5"
enum { CHAIN_PROBE_ONE_FROM = 89, CHAIN_PROBE_ONE_HEAD = 37 };
typedef enum { CHAIN_PROBE_OFF, CHAIN_PROBE_ONE, CHAIN_PROBE_ALL } chain_probe_policy;
static const chain_probe_policy chain_probe_arms[] = {
    CHAIN_PROBE_OFF, CHAIN_PROBE_ONE, CHAIN_PROBE_ALL,
    CHAIN_PROBE_ALL, CHAIN_PROBE_ONE, CHAIN_PROBE_OFF,
};

static bool chain_probe_candidate(unsigned next_band, unsigned prior_head,
                                  unsigned required, unsigned sent)
{
    return next_band < BANDS && prior_head < required && required <= sent;
}

static bool chain_probe_enabled(chain_probe_policy policy, unsigned from, unsigned required)
{
    return policy == CHAIN_PROBE_ALL ||
           (policy == CHAIN_PROBE_ONE && from == CHAIN_PROBE_ONE_FROM &&
            required == CHAIN_PROBE_ONE_HEAD);
}
#elif defined(SDOV_CHAIN_HOT)
#define CHAIN_ARMS "serial0/early1/early2/serial3"
#elif defined(SDOV_CHAIN_RESIDENT) && defined(SDOV_CHAIN_WATCH)
#define CHAIN_ARMS "tile0/resident1/resident2/tile3/tile4/resident5/resident6/tile7"
#elif defined(SDOV_CHAIN_RESIDENT)
#define CHAIN_ARMS "tile0/resident1/resident2/tile3"
#elif defined(SDOV_CHAIN_BALANCE)
#define CHAIN_ARMS "h0/c1/s2/s3/c4/h5/c6/s7/h8/h9/s10/c11/s12/h13/c14/c15/h16/s17"
#elif defined(SDOV_CHAIN_DISTINCT)
#define CHAIN_ARMS "k144_0/k160_1/k160_2/k144_3"
#elif defined(SDOV_CHAIN_PHASE)
#define CHAIN_ARMS "k144_0/k160_1/k176_2/k204_3/k204_4/k176_5/k160_6/k144_7"
#elif defined(SDOV_CHAIN_PARTITION)
#define CHAIN_ARMS "hybrid0/compact1/aligned2/aligned3/compact4/hybrid5"
#elif defined(SDOV_CHAIN_TILE)
#define CHAIN_ARMS "serial0/tile1/tile2/serial3"
#else
#define CHAIN_ARMS "full0/slots1/slots2/full3"
#endif
enum { CHAIN_SLOTS = 2, CHAIN_SLOT_BYTES = GATE_BYTES };
#else
#define CHAIN_ARMS "pair0/chain1/chain2/pair3"
#endif
#ifdef SDOV_CHAIN_WATCH
#ifdef SDOV_CHAIN_PARTITION
#define CHAIN_WATCH_ARMS CHAIN_ARMS
#elif defined(SDOV_CHAIN_TILE)
#define CHAIN_WATCH_ARMS CHAIN_ARMS "/serial4/tile5/tile6/serial7"
#else
#define CHAIN_WATCH_ARMS CHAIN_ARMS "/pair4/chain5/chain6/pair7"
#endif
enum { CHAIN_WATCH_BAND = 0 };
#endif

static unsigned chain_extent_jobs(unsigned experts, bool chain, unsigned expert, unsigned band,
                                  unsigned observed, unsigned acked, unsigned sent,
                                  unsigned jobs, unsigned prefix_sectors)
{
    const unsigned next = sent / jobs, posted = sent % jobs;
    if (next >= experts)
        return 0;
    if (posted == SLICE_PREFIX_JOBS)
        return acked == EXTENT_SECTORS ? jobs - SLICE_PREFIX_JOBS : 0;
    if (!chain && next == 2)
        return expert == 2 && band == 0 && acked == EXTENT_SECTORS ? jobs : 0;
    if (next == expert + 1 && observed >= (expert + 1) * jobs - 2 &&
        acked >= prefix_sectors)
        return SLICE_PREFIX_JOBS;
    return 0;
}

#if !defined(SDOV_CHAIN_PARTITION) || !defined(__mips__)
static unsigned chain_jobs(unsigned experts, bool chain, unsigned expert, unsigned band, unsigned observed,
                           unsigned acked, unsigned sent)
{
    return chain_extent_jobs(experts, chain, expert, band, observed, acked, sent,
                             DUO_JOBS, SLICE_PREFIX_SECTORS);
}
#endif
#ifdef SDOV_CHAIN_ALL_HOT
enum { CHAIN_HOT_STRIDE = 0x00140000, CHAIN_HOT_GUARD = 16 };
_Static_assert(CART_SCRATCH % PI_PAGE == 0 && CHAIN_HOT_STRIDE % PI_PAGE == 0 &&
               CHAIN_HOT_STRIDE >= SD_BYTES + 2 * CHAIN_HOT_GUARD &&
               CART_SCRATCH - CHAIN_HOT_GUARD >= 1024 * 1024 &&
               CART_SCRATCH + (DUO_BUNDLES - 1) * CHAIN_HOT_STRIDE +
               SD_BYTES + CHAIN_HOT_GUARD <= 0x03800000,
               "four page-aligned guarded windows must fit outside the ROM and USB reserve");
static unsigned chain_all_hot_cart(unsigned ordinal)
{
    return CART_SCRATCH + ordinal * CHAIN_HOT_STRIDE;
}
#endif

#ifdef SDOV_CHAIN_HOT
enum { CHAIN_HOT_CART = 0x02400000, CHAIN_COLD_JOBS = (DUO_BUNDLES - 1) * DUO_JOBS };
_Static_assert(CHAIN_HOT_CART >= CART_SCRATCH + SD_BYTES &&
               CHAIN_HOT_CART + SD_BYTES <= 0x03800000 && CHAIN_HOT_CART % PI_PAGE == 0,
               "resident extent must be aligned and separate from the cold and reserved ranges");

static unsigned chain_hot_jobs(bool early, unsigned ordinal, unsigned band, unsigned observed,
                               unsigned acked, unsigned sent)
{
    if (!sent)
        return ordinal == (early ? 0u : 1u) && !band ? DUO_JOBS : 0;
    if (!ordinal)
        return 0;
    return chain_jobs(DUO_BUNDLES - 1, true, ordinal - 1, band, observed, acked, sent);
}

static unsigned chain_hot_fence(unsigned ordinal, unsigned local)
{
    return ordinal ? (ordinal - 1) * DUO_JOBS + local : 0;
}
#endif
#endif

#if !defined(SDOV_CHAIN) || !defined(__mips__)
static unsigned slice_jobs(duo_policy policy, unsigned head, unsigned sectors, unsigned posted)
{
    if (!posted && head >= 9) {
        if (policy != DUO_SINGLE)
            return DUO_JOBS;
        if (sectors >= SLICE_PREFIX_SECTORS)
            return SLICE_PREFIX_JOBS;
    }
    if (posted == SLICE_PREFIX_JOBS && sectors == EXTENT_SECTORS)
        return DUO_JOBS - SLICE_PREFIX_JOBS;
    return 0;
}
#endif

#ifdef SDOV_BRIDGE
#ifdef SDOV_MID
#define BRIDGE_ARMS "bridge0/mid1/mid2/bridge3"
enum { MID_FROM = 33, MID_TILE = 6, MID_HEAD = 15 };

static bool mid_candidate(unsigned band, unsigned head, unsigned sent)
{
    return band == MID_FROM && head < MID_HEAD && sent >= MID_HEAD;
}
#else
#define BRIDGE_ARMS "within0/bridge1/bridge2/within3"
#endif
enum { BRIDGE_HEAD = DUO_JOBS + 1 };
_Static_assert(CART_SCRATCH % PI_PAGE == 0 && GATE_BYTES == 52224 &&
               GATE_BYTES <= PI_LIMIT, "B0 is one page-safe PI request");

static unsigned bridge_prefix(bool enabled, unsigned index, unsigned observed,
                              unsigned sent, unsigned acked)
{
    return enabled && index == BANDS - 1 && acked == EXTENT_SECTORS &&
           observed >= BRIDGE_HEAD && sent >= BRIDGE_HEAD ? GATE_BYTES : 0;
}
#endif

#ifdef SDOV_TAIL_RELEASE
#define TAIL_RELEASE_ARMS "early0/before1/after2/after3/before4/early5"

static const uint32_t tail_release_minimum[] = {0, 3750000, 4218750, 4218750, 3750000, 0};

typedef struct {
    int band;
    uint32_t count;
} tail_release_check;

typedef struct {
    uint32_t minimum, deferred, idle_waits, idle_ticks;
    tail_release_check eligible, last, release;
} tail_release_clock;

static bool tail_release_test(tail_release_clock *clock, unsigned band, uint32_t start, uint32_t count)
{
    tail_release_check check = {(int)band, count};
    if (clock->eligible.band < 0)
        clock->eligible = check;
    if (count - start >= clock->minimum) {
        clock->release = check;
        return true;
    }
    clock->last = check;
    ++clock->deferred;
    return false;
}

static uint32_t tail_release_idle(uint32_t start, uint32_t count, uint32_t minimum, uint32_t limit)
{
    uint32_t elapsed = count - start;
    if (elapsed >= minimum)
        return 0;
    uint32_t remaining = minimum - elapsed;
    return remaining < limit ? remaining : limit;
}
#endif
#endif
#endif

#if !defined(SDOV_DUO) || defined(SDOV_CHAIN_DISTINCT) || !defined(__mips__)
static unsigned window_cluster_sample(unsigned offset, unsigned cluster, unsigned cluster_bytes)
{
    if (cluster == 0)
        return offset;
    return (offset / cluster_bytes + cluster) * cluster_bytes;
}
#endif
#endif

#if !defined(SDOV_RESTART) || !defined(__mips__)
typedef struct {
    const char *name;
    unsigned jobs, first_jobs, first_sectors, second_sectors;
#if defined(SDOV_WINDOW) || !defined(__mips__)
    const uint16_t *sector_prefix;
#endif
} extent_plan;

#if defined(SDOV_CHAIN_PHASE) || defined(SDOV_CHAIN_BALANCE)
#define CHAIN_PHASE_PREFIX(k) {0, k, k + 256, k + 2 * 256, k + 3 * 256, k + 4 * 256, \
                               k + 5 * 256, k + 6 * 256, k + 7 * 256, k + 8 * 256, EXTENT_SECTORS}
static const uint16_t chain_phase_prefix[][11] = {
    CHAIN_PHASE_PREFIX(144), CHAIN_PHASE_PREFIX(160),
#if defined(SDOV_CHAIN_PHASE) && !defined(SDOV_CHAIN_DISTINCT)
    CHAIN_PHASE_PREFIX(176), CHAIN_PHASE_PREFIX(204),
#endif
};
#undef CHAIN_PHASE_PREFIX
#endif

#ifdef SDOV_CHAIN_BALANCE
enum { CHAIN_PARTITION_BASE = HYBRID_PLAN, CHAIN_PARTITION_PLANS = 3,
       BALANCE_H = HYBRID_PLAN, BALANCE_C, BALANCE_S, BALANCE_BLOCK_CASES = 6 };
static const unsigned chain_partition_arms[] = {
    BALANCE_H, BALANCE_C, BALANCE_S, BALANCE_S, BALANCE_C, BALANCE_H,
    BALANCE_C, BALANCE_S, BALANCE_H, BALANCE_H, BALANCE_S, BALANCE_C,
    BALANCE_S, BALANCE_H, BALANCE_C, BALANCE_C, BALANCE_H, BALANCE_S,
};
#elif defined(SDOV_CHAIN_PHASE)
enum { CHAIN_PARTITION_BASE = HYBRID_PLAN + 1,
       CHAIN_PARTITION_PLANS = sizeof(chain_phase_prefix) / sizeof(chain_phase_prefix[0]) };
static const unsigned chain_partition_arms[] = {
    CHAIN_PARTITION_BASE, CHAIN_PARTITION_BASE + 1,
#ifndef SDOV_CHAIN_DISTINCT
    CHAIN_PARTITION_BASE + 2, CHAIN_PARTITION_BASE + 3,
    CHAIN_PARTITION_BASE + 3, CHAIN_PARTITION_BASE + 2,
#endif
    CHAIN_PARTITION_BASE + 1, CHAIN_PARTITION_BASE,
};
#elif defined(SDOV_CHAIN_PARTITION)
enum { COMPACT_PLAN = HYBRID_PLAN + 1, ALIGNED_PLAN };
#ifdef SDOV_CHAIN_RESIDENT
enum { CHAIN_PARTITION_BASE = COMPACT_PLAN, CHAIN_PARTITION_PLANS = 1 };
#else
enum { CHAIN_PARTITION_BASE = HYBRID_PLAN, CHAIN_PARTITION_PLANS = 3 };
#endif
static const uint16_t compact_prefix[] = {
    0, 144, 400, 656, 912, 1168, 1424, 1680, 1936, 2192, EXTENT_SECTORS,
};
static const uint16_t aligned_prefix[] = {
    0, 204, 459, 714, 969, 1224, 1479, 1734, 1989, 2244, EXTENT_SECTORS,
};
static const unsigned chain_partition_arms[] = {
#ifdef SDOV_CHAIN_RESIDENT
    COMPACT_PLAN, COMPACT_PLAN, COMPACT_PLAN, COMPACT_PLAN,
#ifdef SDOV_CHAIN_WATCH
    COMPACT_PLAN, COMPACT_PLAN, COMPACT_PLAN, COMPACT_PLAN,
#endif
#else
    HYBRID_PLAN, COMPACT_PLAN, ALIGNED_PLAN, ALIGNED_PLAN, COMPACT_PLAN, HYBRID_PLAN,
#endif
};
#endif

static const extent_plan extent_plans[] = {
    {.name = "short", .jobs = JOBS, .first_jobs = JOBS,
     .first_sectors = JOB_SECTORS, .second_sectors = JOB_SECTORS},
    {.name = "natural", .jobs = BANDS, .first_jobs = GATE_BANDS,
     .first_sectors = GATE_SECTORS, .second_sectors = DOWN_SECTORS},
    {.name = "uniform", .jobs = EXTENT_SECTORS / UNIFORM_SECTORS,
     .first_jobs = EXTENT_SECTORS / UNIFORM_SECTORS,
     .first_sectors = UNIFORM_SECTORS, .second_sectors = UNIFORM_SECTORS},
#if defined(SDOV_WINDOW) || !defined(__mips__)
    [HYBRID_PLAN] = {.name = "hybrid", .jobs = sizeof(hybrid_prefix) / sizeof(hybrid_prefix[0]) - 1,
     .sector_prefix = hybrid_prefix},
#ifdef SDOV_CHAIN_BALANCE
    [BALANCE_C] = {.name = "k144", .jobs = 10, .sector_prefix = chain_phase_prefix[0]},
    [BALANCE_S] = {.name = "k160", .jobs = 10, .sector_prefix = chain_phase_prefix[1]},
#elif defined(SDOV_CHAIN_PHASE)
    [CHAIN_PARTITION_BASE] = {.name = "k144", .jobs = 10, .sector_prefix = chain_phase_prefix[0]},
    {.name = "k160", .jobs = 10, .sector_prefix = chain_phase_prefix[1]},
#ifndef SDOV_CHAIN_DISTINCT
    {.name = "k176", .jobs = 10, .sector_prefix = chain_phase_prefix[2]},
    {.name = "k204", .jobs = 10, .sector_prefix = chain_phase_prefix[3]},
#endif
#elif defined(SDOV_CHAIN_PARTITION)
    [COMPACT_PLAN] = {
#ifdef SDOV_CHAIN_RESIDENT
        .name = "k144",
#else
        .name = "compact",
#endif
        .jobs = 10, .sector_prefix = compact_prefix,
    },
    [ALIGNED_PLAN] = {.name = "aligned", .jobs = 10, .sector_prefix = aligned_prefix},
#else
    {.name = "compact", .jobs = 10, .first_jobs = 1,
     .first_sectors = 144, .second_sectors = 256},
#endif
#endif
};

static unsigned extent_sector(const extent_plan *plan, unsigned jobs)
{
#if defined(SDOV_WINDOW) || !defined(__mips__)
    if (plan->sector_prefix)
        return plan->sector_prefix[jobs];
#endif
    if (jobs <= plan->first_jobs)
        return jobs * plan->first_sectors;
    return plan->first_jobs * plan->first_sectors +
           (jobs - plan->first_jobs) * plan->second_sectors;
}

#if defined(SDOV_CHAIN_PARTITION) && (defined(__mips__) || defined(SDOV_CHAIN_DISTINCT))
static unsigned partition_compare_oracles(const uint8_t *a, const uint8_t *b,
                                          unsigned equal[CHAIN_PARTITION_PLANS][DUO_JOBS])
{
    unsigned whole = 0;
    for (unsigned k = 0; k < CHAIN_PARTITION_PLANS; ++k) {
        const extent_plan *plan = &extent_plans[CHAIN_PARTITION_BASE + k];
        for (unsigned job = 0; job < plan->jobs; ++job) {
            const unsigned first = extent_sector(plan, job), last = extent_sector(plan, job + 1);
            unsigned same = 0;
            for (unsigned i = first; i < last; ++i) {
                const unsigned offset = i * SECTOR_BYTES;
                same += !memcmp(a + offset, b + offset, SECTOR_BYTES);
            }
            equal[k][job] = same;
            whole += same == last - first;
        }
    }
    return whole;
}
#endif

static unsigned extent_job_fence(const extent_plan *plan, unsigned band_end)
{
#if defined(SDOV_WINDOW) || !defined(__mips__)
    if (plan->sector_prefix) {
        unsigned required = (band_end + SECTOR_BYTES - 1) / SECTOR_BYTES;
        unsigned fence = 1;
        while (fence < plan->jobs && plan->sector_prefix[fence] < required)
            ++fence;
        return fence;
    }
#endif
    unsigned first_bytes = plan->first_sectors * SECTOR_BYTES;
    unsigned split = plan->first_jobs * first_bytes;
    if (band_end <= split)
        return (band_end + first_bytes - 1) / first_bytes;
    unsigned second_bytes = plan->second_sectors * SECTOR_BYTES;
    return plan->first_jobs + (band_end - split + second_bytes - 1) / second_bytes;
}
#endif

#ifdef SDOV_GATED_LOOK
static bool duo_look_ready(bool enabled, unsigned band, unsigned observed, unsigned fence)
{
    return enabled && band < BANDS && observed >= fence;
}

#if defined(SDOV_WATCH) && !defined(SDOV_TAIL_RELEASE) && !defined(SDOV_BRIDGE) && \
    (!defined(SDOV_CHAIN_PARTITION) || defined(SDOV_CHAIN_RESIDENT))
#define GATED_LOOK_WATCH_ARMS "serial0/look1/look2/serial3/serial4/look5/look6/serial7"

static bool gated_look_case(unsigned index)
{
    unsigned arm = index % 4;
    return arm == 1 || arm == 2;
}

static bool gated_look_record(unsigned index)
{
    return (index % 2) != (index / 4);
}
#endif
#endif

static inline unsigned extent_dat_command(unsigned sectors)
{
    return (sectors - 1) << 4 | 5;
}

/* Repeat a proven different source across the scratch window. A candidate
 * congruent to zero would necessarily leave its own sector unchanged. */
static int prefill_source(const uint8_t *data)
{
    for (unsigned start = 1; start + PREFILL_SECTORS <= EXTENT_SECTORS; ++start) {
        if (start % PREFILL_SECTORS == 0)
            continue;
        unsigned sector = 0;
        for (; sector < EXTENT_SECTORS; ++sector) {
            unsigned source = start + sector % PREFILL_SECTORS;
            if (!memcmp(data + source * SECTOR_BYTES, data + sector * SECTOR_BYTES, SECTOR_BYTES))
                break;
        }
        if (sector == EXTENT_SECTORS)
            return (int)start;
    }
    return -1;
}
#endif

#if (defined(SDOV_ENGINE) && !defined(SDOV_STREAM) && !defined(SDOV_RESTART)) || !defined(__mips__)
/* One previously empty queue, one submitted job, zero wrap. */
static int engine_status(bool stock, uint32_t raw)
{
    if (stock)
        return raw & (1u << 31) ? 0 : raw & (1u << 30) ? -1 : 1;
    unsigned head = (raw >> 16) & 63;
    if (raw >> 28 != 8 || (raw & 63) != 1 || head > 1)
        return -1;
    if (head == 1)
        return raw & (1u << 15) ? -1 : 1;
    return 0;
}
#endif

#if defined(SDOV_STREAM) || !defined(__mips__)
enum { STREAM_JOBS = 8, STREAM_BYTES = STREAM_JOBS * JOB_BYTES, STREAM_CASES = 32 };

static unsigned stream_arm(unsigned n)
{
    /* Each treatment occurs once in each position, then reverse the order
     * for the second cadence. Bit 0 means paced, bit 1 means adjacent. */
    static const unsigned order[] = {0, 1, 3, 2};
    return (order[n < 16 ? n % 4 : 3 - n % 4] + n / 4) % 4;
}

#if defined(SDOV_PACE) || !defined(__mips__)
/* Keep all four treatments on the first LBA. The zero-delay paced arm
 * publishes only after HEAD, whereas the queue exposes eight jobs at once. */
static unsigned pace_delay(unsigned arm)
{
    static const unsigned waits[] = {0, 0, 20, 80};
    return waits[arm];
}
#endif

#endif

#if defined(SDOV_STREAM) || defined(SDOV_RESTART) || !defined(__mips__)
static bool stream_head(uint32_t raw, unsigned before, unsigned tail, unsigned *head)
{
    unsigned seen = (raw >> 16) & 63;
    if (raw >> 28 != 8 || (raw & 63) != tail || seen < before || seen > tail ||
        (seen == tail && (raw & (1u << 15))))
        return false;
    *head = seen;
    return true;
}
#endif

#ifdef SDOV_RESTART
static const unsigned restart_offset[] = {
    2 * SD_BYTES, 3 * SD_BYTES,
#ifdef SDOV_PHASE_HOLDOUT
    4 * SD_BYTES, 5 * SD_BYTES, 6 * SD_BYTES, 7 * SD_BYTES,
#endif
};
enum { RESTART_WINDOWS = sizeof(restart_offset) / sizeof(restart_offset[0]) };
#ifdef SDOV_PHASE
enum { PHASE_INTERIOR_JOBS = 8, PHASE_INTERIOR_SECTORS = 256, PHASE_EDGES_SECTORS = 400,
       PHASE_JOBS = PHASE_INTERIOR_JOBS + 2, RESTART_POLL_US = 50 };
_Static_assert(PHASE_INTERIOR_JOBS * PHASE_INTERIOR_SECTORS + PHASE_EDGES_SECTORS == EXTENT_SECTORS &&
               (unsigned)PHASE_JOBS <= RING_USABLE, "phase descriptor geometry");
#ifdef SDOV_PHASE_CROSS
enum { PHASE_CROSS_ORIGIN = 0x02020000, PHASE_CROSS_MIN = 0x02018800,
       PHASE_CROSS_END = 0x02159800, PHASE_CROSS_DELTA = (204 - 144) * SECTOR_BYTES };
_Static_assert(PHASE_CROSS_ORIGIN - PHASE_CROSS_DELTA == PHASE_CROSS_MIN &&
               PHASE_CROSS_ORIGIN + PHASE_CROSS_DELTA + SD_BYTES == PHASE_CROSS_END,
               "crossed stage windows fit their reserved cart scratch");
static const unsigned phase_cross[][2] = {{144, 144}, {204, 144}, {204, 204}, {144, 204}};
enum { PHASE_CHOICES = sizeof(phase_cross) / sizeof(phase_cross[0]),
       RESTART_ARMS = 2 * PHASE_CHOICES };

static const unsigned *phase_cross_arm(unsigned arm)
{
    return phase_cross[arm < PHASE_CHOICES ? arm : RESTART_ARMS - 1 - arm];
}

static unsigned phase_cross_base(unsigned k, unsigned d)
{
    return PHASE_CROSS_ORIGIN + d * SECTOR_BYTES - k * SECTOR_BYTES;
}
#elif defined(SDOV_PHASE_SPLIT)
static const unsigned phase_split_cuts[] = {0, 96, 112, 128, 128, 112, 96, 0};
enum { PHASE_CHOICES = sizeof(phase_split_cuts) / sizeof(phase_split_cuts[0]),
       RESTART_ARMS = 2 * PHASE_CHOICES };
_Static_assert(2 * PHASE_INTERIOR_JOBS + 2 <= RING_USABLE,
               "split phase descriptors fit one publication");
#else
#ifdef SDOV_PHASE_HOLDOUT
static const unsigned phase_prefixes[] = {144, 160};
#else
static const unsigned phase_prefixes[] = {144, 145, 146, 148, 152, 160, 176, 204};
#endif
enum { PHASE_CHOICES = sizeof(phase_prefixes) / sizeof(phase_prefixes[0]),
       RESTART_ARMS = 2 * PHASE_CHOICES };
#endif

static unsigned restart_arm_setting(unsigned arm)
{
#ifdef SDOV_PHASE_CROSS
    return phase_cross_arm(arm)[0];
#elif defined(SDOV_PHASE_SPLIT)
    return arm < PHASE_CHOICES ? 144 : 160;
#else
    return phase_prefixes[arm < PHASE_CHOICES ? arm : RESTART_ARMS - 1 - arm];
#endif
}

static unsigned restart_job_count(unsigned setting, unsigned cut)
{
    (void)setting;
    return cut ? 2 * PHASE_INTERIOR_JOBS + 2 : PHASE_JOBS;
}

static unsigned restart_sector(unsigned prefix, unsigned cut, unsigned job)
{
    if (job == 0)
        return 0;
    if (job == restart_job_count(prefix, cut))
        return EXTENT_SECTORS;
    const unsigned interior = job - 1;
    if (cut)
        return prefix + (interior / 2) * PHASE_INTERIOR_SECTORS + (interior % 2) * cut;
    return prefix + interior * PHASE_INTERIOR_SECTORS;
}
#else
enum { RESTART_PREFIX = 102, RESTART_CENTER = 2048, RESTART_TAIL_FIRST = 230,
       RESTART_TAIL_LAST = 68, RESTART_POLL_US = 50 };
_Static_assert(RESTART_PREFIX + RESTART_CENTER + RESTART_TAIL_FIRST + RESTART_TAIL_LAST ==
               EXTENT_SECTORS, "restart descriptors cover the file window");
_Static_assert(RESTART_CENTER / 64 + 3 <= RING_USABLE, "one publication fits the empty ring");
static const unsigned restart_units[] = {256, 128, 64, 64, 128, 256};
enum { RESTART_ARMS = sizeof(restart_units) / sizeof(restart_units[0]) };

static unsigned restart_arm_setting(unsigned arm)
{
    return restart_units[arm];
}

static unsigned restart_job_count(unsigned setting, unsigned cut)
{
    (void)cut;
    return RESTART_CENTER / setting + 3;
}

static unsigned restart_sector(unsigned unit, unsigned cut, unsigned job)
{
    (void)cut;
    const unsigned centers = RESTART_CENTER / unit;
    if (job == 0)
        return 0;
    if (job <= centers + 1)
        return RESTART_PREFIX + (job - 1) * unit;
    if (job == centers + 2)
        return EXTENT_SECTORS - RESTART_TAIL_LAST;
    return EXTENT_SECTORS;
}
#endif

static unsigned restart_arm_cut(unsigned arm)
{
#ifdef SDOV_PHASE_SPLIT
    return phase_split_cuts[arm % PHASE_CHOICES];
#else
    (void)arm;
    return 0;
#endif
}
#endif

#if !defined(SDOV_ENGINE) || defined(SDOV_RESTART)
static unsigned burst_size(unsigned offset, unsigned remaining)
{
    unsigned page_left = PI_PAGE - offset % PI_PAGE;
    unsigned bytes = remaining < PI_LIMIT ? remaining : PI_LIMIT;
    return bytes < page_left ? bytes : page_left;
}
#endif

#ifndef SDOV_ENGINE
static unsigned band_size(unsigned band)
{
    return band < GATE_BANDS ? GATE_BYTES : DOWN_BYTES;
}

#ifdef SDOV_CHAIN_SLOTS
static unsigned chain_slot(unsigned global_band)
{
    return global_band % CHAIN_SLOTS;
}

static unsigned chain_band_begin(unsigned band)
{
    return band < GATE_BANDS ? band * GATE_BYTES :
           GATE_BANDS * GATE_BYTES + (band - GATE_BANDS) * DOWN_BYTES;
}
#endif

#if defined(SDOV_RSP_LOOKAHEAD) && (!defined(SDOV_DUO) || !defined(__mips__))
static unsigned lookahead_bytes(unsigned offset, unsigned end)
{
    return burst_size(CART_SCRATCH + offset, end - offset);
}
#endif

/* Each arm repeats the same exact 64 KiB payload. Shorter bursts only
 * change how often the guest can poll, refill and release an expert band. */
#if defined(SDOV_CADENCE) || !defined(__mips__)
#if defined(SDOV_VOLUME) || !defined(__mips__)
static const unsigned volumes[] = {0, 1024 * 1024, 1536 * 1024};
#endif
#if !defined(SDOV_VOLUME) && !defined(SDOV_JOIN)
static const unsigned intervals[] = {16384, 32768,
#ifndef SDOV_CONSUMER
                                     PI_LIMIT,
#endif
};
#endif
static unsigned background_offset(unsigned pos)
{
    return ROM_OFFSET + pos % PI_LIMIT;
}

#if defined(SDOV_JOIN) || !defined(__mips__)
enum { JOIN_BYTES = 32768 };
static bool can_join(unsigned bg, unsigned total)
{
    return bg < total && total - bg >= JOIN_BYTES;
}
#endif
#endif

#endif

#if defined(SDOV_CADENCE) || defined(SDOV_EXTENT) || !defined(__mips__)
static unsigned guard_errors(const volatile uint8_t *data, unsigned bytes)
{
    unsigned errors = 0;
    for (int i = 0; i < 16; ++i) {
        errors += data[i - 16] != 0x5a;
        errors += data[bytes + i] != 0xa5;
    }
    return errors;
}

static void set_guards(volatile uint8_t *data, unsigned bytes)
{
    for (int i = 0; i < 16; ++i) {
        data[i - 16] = 0x5a;
        data[bytes + i] = 0xa5;
    }
}
#endif

#ifndef SDOV_ENGINE
#ifdef SDOV_DUO
static void duo_poison_destination(uint8_t *data, const uint8_t *oracle, unsigned bytes)
{
    set_guards(data, bytes);
    for (unsigned i = 0; i < bytes; ++i)
        data[i] = oracle[i] ^ 0xff;
}
#endif

#ifndef SDOV_EXTENT
static unsigned releases_at(unsigned band_end, bool full)
{
    return full ? JOBS : (band_end + JOB_BYTES - 1) / JOB_BYTES;
}
#endif

#if !defined(SDOV_DUO) || !defined(__mips__)
static unsigned jobs_to_send(unsigned sent, unsigned observed, unsigned total_jobs)
{
    unsigned room = RING_USABLE - (sent - observed);
    unsigned remaining = total_jobs - sent;
    return remaining < room ? remaining : room;
}
#endif

static unsigned head_advance(unsigned observed, unsigned raw_status)
{
    return ((raw_status >> 16) - observed) & (RING_SLOTS - 1);
}

static uint32_t next_payload(uint32_t seed)
{
    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;
    return seed;
}

#if !defined(SDOV_DUO) || !defined(__mips__)
static unsigned background_bad(const uint8_t *data)
{
    uint32_t seed = 0x9e3779b9u;
    unsigned bad = 0;
    for (unsigned i = 0; i < PI_LIMIT; ++i) {
        seed = next_payload(seed);
        bad += data[i] != (uint8_t)seed;
    }
    return bad;
}
#endif
#endif

#if defined(SDOV_CONSUMER) || !defined(__mips__)
enum { CACHE_LINE_BYTES = 16, EMPTY_LIMIT = 512 };
_Static_assert(GATE_BYTES % CACHE_LINE_BYTES == 0 && DOWN_BYTES % CACHE_LINE_BYTES == 0,
               "consumer invalidation must not share boundary lines");

static __attribute__((noinline)) uint32_t sum_words(const volatile uint32_t *words, unsigned bytes)
{
    uint32_t sum = 0;
    for (unsigned i = 0; i < bytes / sizeof(*words); ++i)
        sum += words[i];
    return sum;
}
#endif

#if defined(SDOV_RSP) && !defined(__mips__)
#include "q8_sd_rsp.inc"
#ifdef SDOV_GATED
#include "q8_sd_gated.inc"
#endif
#endif

#ifndef __mips__
#include <assert.h>

int main(int argc, char **argv)
{
    assert(argc == 2);
#ifdef SDOV_CHAIN_PROBE
    assert(chain_probe_candidate(6, 36, 37, 39));
    assert(!chain_probe_candidate(BANDS, 36, 37, 39));
    assert(!chain_probe_candidate(6, 37, 37, 39));
    assert(!chain_probe_candidate(6, 36, 37, 36));
    for (unsigned i = 0; i < sizeof(chain_probe_arms) / sizeof(chain_probe_arms[0]); ++i) {
        assert(chain_probe_enabled(chain_probe_arms[i], 89, 37) == (i > 0 && i < 5));
        assert(chain_probe_enabled(chain_probe_arms[i], 88, 37) == (i == 2 || i == 3));
        assert(chain_probe_enabled(chain_probe_arms[i], 89, 36) == (i == 2 || i == 3));
    }
#endif
    assert(!pace_delay(0) && !pace_delay(1) && pace_delay(2) == 20 && pace_delay(3) == 80);
    assert(engine_status(false, 0x85008001u) == 0);
    assert(engine_status(false, 0x80010001u) == 1);
    assert(engine_status(false, 0x80018001u) < 0);
    assert(engine_status(false, 0xc0000001u) < 0);
    assert(engine_status(false, 0x80010002u) < 0);
    assert(engine_status(true, 0x80000073u) == 0 && engine_status(true, 0x73) == 1);
    assert(engine_status(true, 0x40000073u) < 0);
    for (unsigned block = 0; block < 2; ++block) {
        unsigned slots[4] = {0};
        for (unsigned pass = 0; pass < 4; ++pass) {
            unsigned mask = 0;
            for (unsigned pos = 0; pos < 4; ++pos) {
                unsigned arm = stream_arm(block*16 + pass*4 + pos);
                mask |= 1u << arm;
                slots[pos] |= 1u << arm;
            }
            assert(mask == 15);
        }
        for (unsigned pos = 0; pos < 4; ++pos)
            assert(slots[pos] == 15);
    }
    unsigned done;
    assert(stream_head(0x88048008u, 1, 8, &done) && done == 4);
    assert(stream_head(0x80080008u, 4, 8, &done) && done == 8);
    assert(!stream_head(0x88038008u, 4, 8, &done));
    assert(!stream_head(0x88048004u, 3, 4, &done));
    assert(!stream_head(0xc0040004u, 3, 4, &done));
    assert(!stream_head(0x80050004u, 3, 4, &done));
    puts("SDOV,HOST,stream_cases=32,balanced=1,head_checks=6");
    static uint8_t payload[PI_LIMIT];
    FILE *file = fopen(argv[1], "rb");
    assert(file != NULL && fread(payload, 1, sizeof(payload), file) == sizeof(payload));
    assert(fclose(file) == 0);
    assert(background_bad(payload) == 0);
    payload[PI_LIMIT - 1] ^= 1;
    assert(background_bad(payload) == 1);
    payload[PI_LIMIT - 1] ^= 1;
    static uint8_t guarded[PI_LIMIT + 32];
    uint8_t *dst = guarded + 16;
    for (unsigned i = 0; i < sizeof(volumes)/sizeof(volumes[0]); ++i) {
        assert(volumes[i] <= BACKGROUND_BYTES && volumes[i] % PI_LIMIT == 0);
        for (unsigned offset = 0; offset < volumes[i]; offset += 32768)
            assert(background_offset(offset) + 32768 <= ROM_OFFSET + PI_LIMIT);
    }
    set_guards(dst, 0);
    assert(!guard_errors(dst, 0));
    for (unsigned consumed = 0; consumed <= BACKGROUND_BYTES; consumed += JOIN_BYTES) {
        unsigned pos = consumed, joined = 0;
        for (unsigned i = 0; i < BANDS && can_join(pos, BACKGROUND_BYTES); ++i) {
            assert(background_offset(pos) + JOIN_BYTES <= ROM_OFFSET + PI_LIMIT);
            pos += JOIN_BYTES;
            ++joined;
        }
        assert(pos <= BACKGROUND_BYTES && (joined == BANDS || pos == BACKGROUND_BYTES));
        assert(!can_join(pos, pos) && !can_join(pos, pos + JOIN_BYTES - 1));
    }
    for (unsigned a = 0; a < sizeof(intervals)/sizeof(intervals[0]); ++a) {
        unsigned n = intervals[a];
        set_guards(dst, PI_LIMIT);
        for (unsigned i = 0; i < BACKGROUND_BYTES; i += n) {
            unsigned off = background_offset(i) - ROM_OFFSET;
            assert(off + n <= PI_LIMIT && off == i % PI_LIMIT);
            for (unsigned j = 0; j < n; ++j)
                dst[off+j] = payload[off+j];
            if (off + n == PI_LIMIT)
                assert(!background_bad(dst));
        }
        assert(!guard_errors(dst, PI_LIMIT));
        dst[-1] ^= 1;
        dst[PI_LIMIT] ^= 1;
        assert(guard_errors(dst, PI_LIMIT) == 2);
    }

    unsigned offset = CART_SCRATCH, splits = 0;
    for (unsigned band = 0; band < BANDS; ++band) {
        unsigned end = offset + band_size(band);
        unsigned needed = releases_at(end - CART_SCRATCH, false);
        assert(needed * JOB_BYTES >= end - CART_SCRATCH);
        assert((needed - 1) * JOB_BYTES < end - CART_SCRATCH);
        assert(releases_at(end - CART_SCRATCH, true) == JOBS);
        for (unsigned part = 0; offset < end; ++part) {
            unsigned size = burst_size(offset, end - offset);
            assert(size > 0 && size <= PI_LIMIT && size % 8 == 0);
            assert(offset / PI_PAGE == (offset + size - 1) / PI_PAGE);
            splits += part != 0;
            offset += size;
        }
    }
    assert(offset == CART_SCRATCH + SD_BYTES && splits == 9);
    assert(burst_size(ROM_OFFSET, PI_LIMIT) == PI_LIMIT);

    static uint8_t prefill_data[SD_BYTES];
    assert(prefill_source(prefill_data) == -1);
    for (unsigned sector = 0; sector < EXTENT_SECTORS; ++sector) {
        prefill_data[sector * SECTOR_BYTES] = sector & 0xff;
        prefill_data[sector * SECTOR_BYTES + 1] = sector >> 8;
    }
    assert(prefill_source(prefill_data) == 1);
#if defined(SDOV_CHAIN_DISTINCT)
    static const unsigned expected_jobs[] = {153, 28, 12, 11, 10, 10};
    static const unsigned first_fence[] = {7, 1, 1, 1, 1, 1};
    static const unsigned distinct_fences[] = {28, 28, 12, 11, 10, 10};
    static const unsigned expected_phase[] = {144, 160};
#elif defined(SDOV_CHAIN_PHASE)
    static const unsigned expected_jobs[] = {153, 28, 12, 11, 10, 10, 10, 10};
    static const unsigned first_fence[] = {7, 1, 1, 1, 1, 1, 1, 1};
    static const unsigned distinct_fences[] = {28, 28, 12, 11, 10, 10, 10, 10};
    static const unsigned expected_phase[] = {144, 160, 176, 204};
#else
    static const unsigned expected_jobs[] = {153, 28, 12, 11, 10, 10};
    static const unsigned first_fence[] = {7, 1, 1, 1, 1, 1};
    static const unsigned distinct_fences[] = {28, 28, 12, 11, 10, 10};
#endif
    static const unsigned hybrid_sectors[] = {102, 256, 256, 256, 256, 256, 256, 256, 256, 230, 68};
    unsigned max_descriptors = 0;
    for (unsigned k = 0; k < sizeof(extent_plans) / sizeof(extent_plans[0]); ++k) {
        const extent_plan *plan = &extent_plans[k];
        assert(plan->jobs == expected_jobs[k] && extent_sector(plan, plan->jobs) == EXTENT_SECTORS);
        for (unsigned j = 0; j < plan->jobs; ++j) {
            unsigned sectors = extent_sector(plan, j + 1) - extent_sector(plan, j);
            unsigned expected = k == 3 ? hybrid_sectors[j] :
                (j < plan->first_jobs ? plan->first_sectors : plan->second_sectors);
#ifdef SDOV_CHAIN_BALANCE
            if (k == BALANCE_C)
                expected = j == 0 ? 144 : 256;
            if (k == BALANCE_S)
                expected = j == 0 ? 160 : j == 9 ? 240 : 256;
#elif defined(SDOV_CHAIN_PHASE)
            if (k >= CHAIN_PARTITION_BASE) {
                const unsigned prefix = expected_phase[k - CHAIN_PARTITION_BASE];
                expected = j == 0 ? prefix : j == 9 ? 400 - prefix : 256;
            }
#elif defined(SDOV_CHAIN_PARTITION)
            if (k == COMPACT_PLAN)
                expected = j ? 256 : 144;
            if (k == ALIGNED_PLAN)
                expected = j == 0 || j == 9 ? 204 : 255;
#endif
            assert(sectors == expected);
            assert(sectors >= 1 && sectors <= 256);
            assert(((extent_dat_command(sectors) >> 4) & 0xff) + 1 == sectors);
            max_descriptors += sectors == 256;
        }
        unsigned band_end = 0, distinct = 0, previous = 0;
        for (unsigned b = 0; b < BANDS; ++b) {
            band_end += band_size(b);
            unsigned fence = extent_job_fence(plan, band_end);
            if (b == 0)
                assert(fence == first_fence[k]);
            distinct += fence != previous;
            previous = fence;
            assert(fence <= plan->jobs);
            assert(extent_sector(plan, fence - 1) * SECTOR_BYTES < band_end);
            assert(extent_sector(plan, fence) * SECTOR_BYTES >= band_end);
        }
        assert(distinct == distinct_fences[k]);
    }
#if defined(SDOV_CHAIN_BALANCE) || defined(SDOV_CHAIN_DISTINCT)
    assert(max_descriptors == 25 && extent_dat_command(256) == 0xff5);
#elif defined(SDOV_CHAIN_PHASE)
    assert(max_descriptors == 41 && extent_dat_command(256) == 0xff5);
#else
    assert(max_descriptors == 17 && extent_dat_command(256) == 0xff5);
#endif
    printf("SDOV,HOST_EXTENT,sectors=%u,plans=%zu,splits=%u,prefill_distinct=1,max_count=0xff,max_jobs=%u\n",
           EXTENT_SECTORS, sizeof(extent_plans) / sizeof(extent_plans[0]), splits, max_descriptors);
    for (unsigned sectors = 1; sectors <= 1024; sectors *= 2) {
        unsigned cluster_bytes = sectors * SECTOR_BYTES;
        unsigned cluster = 0;
        for (unsigned sample = window_cluster_sample(WINDOW_BYTES, 0, cluster_bytes);
             sample < WINDOW_BYTES + SD_BYTES;
             sample = window_cluster_sample(WINDOW_BYTES, ++cluster, cluster_bytes)) {
            assert(sample % SECTOR_BYTES == 0 && sample >= WINDOW_BYTES);
            assert(sample / cluster_bytes == WINDOW_BYTES / cluster_bytes + cluster);
            assert(cluster ? sample % cluster_bytes == 0 : sample == WINDOW_BYTES);
        }
        assert(cluster == (WINDOW_BYTES + SD_BYTES - 1) / cluster_bytes -
                          WINDOW_BYTES / cluster_bytes + 1);
    }
    puts("SDOV,HOST_WINDOW,cluster_shapes=11,valid_samples=1");

#ifdef SDOV_RESTART
#ifdef SDOV_PHASE_HOLDOUT
    assert(RESTART_WINDOWS == 6 && RESTART_ARMS == 4);
#endif
    for (unsigned i = 0; i < RESTART_WINDOWS; ++i) {
        const unsigned offset = restart_offset[i];
        assert(offset / SECTOR_BYTES == 4896 + 2448 * i);
        for (unsigned sectors = 1; sectors <= 1024; sectors *= 2) {
            const unsigned cluster_bytes = sectors * SECTOR_BYTES;
            unsigned cluster = 0;
            for (unsigned sample = window_cluster_sample(offset, 0, cluster_bytes);
                 sample < offset + SD_BYTES;
                 sample = window_cluster_sample(offset, ++cluster, cluster_bytes))
                assert(sample % SECTOR_BYTES == 0 &&
                       sample / cluster_bytes == offset / cluster_bytes + cluster);
            assert(cluster == (offset + SD_BYTES - 1) / cluster_bytes - offset / cluster_bytes + 1);
        }
    }
    for (unsigned i = 0; i < RESTART_ARMS; ++i) {
        const unsigned setting = restart_arm_setting(i);
        const unsigned cut = restart_arm_cut(i);
        const unsigned jobs = restart_job_count(setting, cut);
#ifndef SDOV_PHASE_SPLIT
        assert(setting == restart_arm_setting(RESTART_ARMS - 1 - i));
#endif
        assert(restart_sector(setting, cut, 0) == 0 &&
               restart_sector(setting, cut, jobs) == EXTENT_SECTORS);
#ifdef SDOV_PHASE
#ifdef SDOV_PHASE_SPLIT
        const unsigned within = i % PHASE_CHOICES;
        const unsigned mirror = i - within + PHASE_CHOICES - 1 - within;
        assert(setting == (i < 8 ? 144u : 160u));
        assert(cut == (within < 4 ? (unsigned[]){0, 96, 112, 128}[within] :
                                      (unsigned[]){128, 112, 96, 0}[within - 4]));
        assert(setting == restart_arm_setting(mirror) && cut == restart_arm_cut(mirror));
        assert(jobs == (cut ? 18u : 10u));
        for (unsigned group = 0; group < PHASE_INTERIOR_JOBS; ++group) {
            const unsigned first = 1 + group * (cut ? 2 : 1);
            assert(restart_sector(setting, cut, first) == setting + group * 256);
            if (cut)
                assert(restart_sector(setting, cut, first + 1) == setting + group * 256 + cut);
            assert(restart_sector(144, 112, 2 + 2 * group) ==
                   restart_sector(160, 96, 2 + 2 * group));
            assert(restart_sector(144, 128, 2 + 2 * group) ==
                   restart_sector(160, 112, 2 + 2 * group));
        }
#elif defined(SDOV_PHASE_CROSS)
        assert(jobs == 10);
        const unsigned d = phase_cross_arm(i)[1];
        const unsigned base = phase_cross_base(setting, d);
        assert(setting == 144 || setting == 204);
        assert(d == 144 || d == 204);
        assert(d == phase_cross_arm(RESTART_ARMS - 1 - i)[1]);
        assert(base >= PHASE_CROSS_MIN && base + SD_BYTES <= PHASE_CROSS_END);
        assert(base % SECTOR_BYTES == 0);
        for (unsigned job = 1; job <= PHASE_INTERIOR_JOBS; ++job) {
            assert(base + restart_sector(setting, cut, job) * SECTOR_BYTES ==
                   PHASE_CROSS_ORIGIN + (d + (job - 1) * 256) * SECTOR_BYTES);
        }
        unsigned stripes = 0, prefill_pi = 0;
        for (unsigned off = 0; off < SD_BYTES; off += PI_LIMIT) {
            unsigned remain = SD_BYTES - off;
            if (remain > PI_LIMIT)
                remain = PI_LIMIT;
            for (unsigned addr = base + off; remain;) {
                const unsigned bytes = burst_size(addr, remain);
                assert(bytes && bytes <= PI_LIMIT && bytes <= remain && bytes % SECTOR_BYTES == 0);
                assert(addr / PI_PAGE == (addr + bytes - 1) / PI_PAGE);
                addr += bytes;
                remain -= bytes;
                ++prefill_pi;
            }
            ++stripes;
        }
        unsigned readback_pi = 0;
        for (unsigned off = 0; off < SD_BYTES; ++readback_pi) {
            const unsigned addr = base + off;
            const unsigned bytes = burst_size(addr, SD_BYTES - off);
            assert(bytes && bytes <= PI_LIMIT && bytes <= SD_BYTES - off && bytes % SECTOR_BYTES == 0);
            assert(addr / PI_PAGE == (addr + bytes - 1) / PI_PAGE);
            off += bytes;
        }
        assert(stripes == 20 && prefill_pi == (d < setting ? 30u : d > setting ? 29u : 20u));
        assert(readback_pi == 20);
#else
        assert(jobs == 10 && setting >= 144 && setting <= 204);
#ifdef SDOV_PHASE_HOLDOUT
        assert(setting == (i == 0 || i == 3 ? 144u : 160u));
#endif
        if (i && i < PHASE_CHOICES)
            assert(setting > restart_arm_setting(i - 1));
#endif
#endif
        for (unsigned j = 0; j < jobs; ++j) {
            const unsigned sectors = restart_sector(setting, cut, j + 1) -
                                     restart_sector(setting, cut, j);
#ifdef SDOV_PHASE
            const unsigned center = cut ? (j % 2 ? cut : 256 - cut) : 256;
            assert(sectors == (j == 0 ? setting : j == jobs - 1 ? 400 - setting : center));
#else
            assert(sectors == (j == 0 ? RESTART_PREFIX : j == jobs - 2 ? RESTART_TAIL_FIRST :
                               j == jobs - 1 ? RESTART_TAIL_LAST : setting));
#endif
            assert(sectors && sectors <= 256);
            assert(extent_dat_command(sectors) == ((sectors - 1) << 4 | 5));
        }
        unsigned head;
        assert(stream_head(0x80008000u | jobs, 0, jobs, &head) && head == 0);
        assert(stream_head(0x80000000u | jobs << 16 | jobs, jobs - 1, jobs, &head) && head == jobs);
        assert(!stream_head(0x80008000u | jobs << 16 | jobs, jobs - 1, jobs, &head));
        assert(!stream_head(0x80000000u | jobs, 1, jobs, &head));
        assert(!stream_head(0xc0010000u | jobs, 0, jobs, &head));
    }
#ifdef SDOV_PHASE_SPLIT
    puts("SDOV,HOST_PHASE_SPLIT,windows=2,arms=32,jobs=10/18,center_groups=8,sectors=2448,paired_starts=2,head_checks=1");
#elif defined(SDOV_PHASE_CROSS)
    puts("SDOV,HOST_PHASE_CROSS,windows=2,arms=16,jobs=10,sectors=2448,poison_pi=30/20/29,readback_pi=20,head_checks=1");
#elif defined(SDOV_PHASE_HOLDOUT)
    puts("SDOV,HOST_PHASE_HOLDOUT,windows=6,arms=24,jobs=10,center_groups=8,sectors=2448,head_checks=1");
#elif defined(SDOV_PHASE)
    puts("SDOV,HOST_PHASE,windows=2,arms=32,jobs=10,center_groups=8,sectors=2448,head_checks=1");
#else
    puts("SDOV,HOST_RESTART,windows=2,arms=12,jobs=11/19/35,center_groups=8,sectors=2448,head_checks=1");
#endif
#endif

    for (unsigned stride = 1; stride <= RING_USABLE; ++stride) {
        unsigned sent = 0, observed = 0;
        while (observed < JOBS) {
            sent += jobs_to_send(sent, observed, JOBS);
            assert(sent - observed <= RING_USABLE && sent <= JOBS);
            unsigned step = sent - observed < stride ? sent - observed : stride;
            unsigned raw = (((observed + step) % RING_SLOTS) << 16) | 0x80000000u;
            assert(head_advance(observed, raw) == step);
            observed += step;
        }
    }
    printf("SDOV,HOST,jobs=%u,bands=%u,page_splits=%u,ring_patterns=%u\n",
           JOBS, BANDS, splits, RING_USABLE);
    static uint32_t words[GATE_BYTES / sizeof(uint32_t)];
    for (unsigned band = 0; band < BANDS; ++band) {
        unsigned bytes = band_size(band);
        unsigned n = bytes / sizeof(*words);
        for (unsigned i = 0; i < n; ++i)
            words[i] = UINT32_MAX - i;
        uint32_t expected = (uint32_t)(n * (uint64_t)UINT32_MAX - n * (uint64_t)(n - 1) / 2);
        assert(sum_words(words, bytes) == expected);
        words[n - 1] ^= 0x10000;
        assert(sum_words(words, bytes) == expected - 0x10000);
    }
    printf("SDOV,HOST,checksum_bands=%u,empty_limit=%u\n", BANDS, EMPTY_LIMIT);
#ifdef SDOV_RSP_LOOKAHEAD
    unsigned carried = 0, split = 0, look_offset = band_size(0);
    for (unsigned band = 1; band < BANDS; ++band) {
        unsigned end = look_offset + band_size(band);
        unsigned bytes = lookahead_bytes(look_offset, end);
        assert(bytes > 0 && bytes <= band_size(band));
        assert((look_offset + bytes - 1) / PI_PAGE == look_offset / PI_PAGE);
        unsigned remainder = end - look_offset - bytes;
        assert(!remainder || (look_offset + bytes) % PI_PAGE == 0);
        assert(!remainder || burst_size(CART_SCRATCH + look_offset + bytes, remainder) == remainder);
        ++carried;
        split += remainder != 0;
        look_offset = end;
    }
    assert(look_offset == SD_BYTES && carried == 27 && split == 9);
    puts("SDOV,HOST_LOOK,eligible_prefixes=27,remaining_suffixes=9,bytes=1253376");
#ifdef SDOV_DUO
    for (unsigned b = 0; b < DUO_BUNDLES; ++b) {
        unsigned offset = 0, chunks = 0;
        for (unsigned j = 0; j < BANDS; ++j) {
            unsigned end = offset + band_size(j);
            while (offset < end) {
#ifdef SDOV_CHAIN
                offset += burst_size(duo_cart[0] + offset, end - offset);
#else
                offset += burst_size(duo_cart[b] + offset, end - offset);
#endif
                ++chunks;
            }
        }
        assert(chunks == 37 && offset == SD_BYTES);
#ifdef SDOV_GATED_LOOK
#ifdef SDOV_CHAIN_DISTINCT
        assert(duo_window[b] == SD_BYTES * (4 + b));
#else
        assert(duo_window[b % (sizeof(duo_window) / sizeof(duo_window[0]))] ==
               SD_BYTES * (2 + b % (sizeof(duo_window) / sizeof(duo_window[0]))));
#endif
        for (unsigned band = 1, end = band_size(0); band < BANDS; ++band) {
            end += band_size(band);
            unsigned fence = b * DUO_JOBS + extent_job_fence(&extent_plans[HYBRID_PLAN], end);
            assert(!duo_look_ready(false, band, fence, fence));
            assert(!duo_look_ready(true, band, fence - 1, fence));
            assert(duo_look_ready(true, band, fence, fence));
        }
        assert(!duo_look_ready(true, BANDS, (b + 1) * DUO_JOBS, (b + 1) * DUO_JOBS));
#else
        assert(duo_window[b] == WINDOW_BYTES * (1 - b));
#endif
    }
    assert(!duo_ready(DUO_DRAIN, 11, 27) && duo_ready(DUO_DRAIN, 11, 28));
    assert(!duo_ready(DUO_HEAD, 10, 0) && duo_ready(DUO_HEAD, 11, 0));
    assert(!duo_ready(DUO_EARLY, 8, 0) && duo_ready(DUO_EARLY, 9, 0));
#ifdef SDOV_CHAIN
    for (unsigned expert = 0; expert < DUO_BUNDLES - 1; ++expert) {
        unsigned first = (expert + 1) * DUO_JOBS, head = expert * DUO_JOBS + 9;
        assert(!chain_jobs(DUO_BUNDLES, true, expert, 20, head - 1, 1382, first));
        assert(!chain_jobs(DUO_BUNDLES, true, expert, 20, head, 1381, first));
        assert(chain_jobs(DUO_BUNDLES, true, expert, 20, head, 1382, first) == 6);
        assert(!chain_jobs(DUO_BUNDLES, true, expert, 27, head, 2447, first + 6));
        assert(chain_jobs(DUO_BUNDLES, true, expert, 27, head, 2448, first + 6) == 5);
        assert(chain_jobs(DUO_BUNDLES, true, expert + 1, 0, head, 2448, first + 6) == 5);
    }
    assert(!chain_jobs(DUO_BUNDLES, false, 1, 27, 22, 2448, 22));
    assert(!chain_jobs(DUO_BUNDLES, false, 2, 0, 22, 2447, 22));
    assert(chain_jobs(DUO_BUNDLES, false, 2, 0, 22, 2448, 22) == 11);
    assert(!chain_jobs(DUO_BUNDLES, true, 3, 27, 44, 2448, 44));
#ifdef SDOV_CHAIN_HOT
    assert(chain_hot_jobs(true, 0, 0, 0, 0, 0) == 11);
    assert(!chain_hot_jobs(false, 0, 0, 0, 0, 0));
    assert(!chain_hot_jobs(false, 0, 27, 0, 2448, 0));
    assert(chain_hot_jobs(false, 1, 0, 0, 0, 0) == 11);
    assert(!chain_hot_jobs(true, 0, 27, 11, 2448, 11));
    for (unsigned ordinal = 1; ordinal < DUO_BUNDLES; ++ordinal) {
        const unsigned first = ordinal * DUO_JOBS;
        const unsigned head = first - DUO_JOBS + 9;
        assert(chain_hot_fence(ordinal, 11) == first);
        if (ordinal + 1 == DUO_BUNDLES) {
            assert(!chain_hot_jobs(true, ordinal, 27, first, 2448, first));
            break;
        }
        assert(!chain_hot_jobs(true, ordinal, 20, head - 1, 1382, first));
        assert(!chain_hot_jobs(true, ordinal, 20, head, 1381, first));
        assert(chain_hot_jobs(true, ordinal, 20, head, 1382, first) == 6);
        assert(!chain_hot_jobs(true, ordinal, 27, head, 2447, first + 6));
        assert(chain_hot_jobs(true, ordinal + 1, 0, head, 2448, first + 6) == 5);
    }
    assert(chain_hot_fence(0, 11) == 0);
    assert(CHAIN_COLD_JOBS == 33);
    puts("SDOV,HOST_CHAIN_HOT,order=b/a/b/a,jobs=33,bands=112,pi=148,early_band=0,serial_band=28,fences=exact");
#else
    puts("SDOV,HOST_CHAIN,windows=4,bands=112,pi=148,jobs=44,prefix=6,tail=5,pair_barrier=exact");
#endif
#ifdef SDOV_CHAIN_SLOTS
    unsigned slot_size[CHAIN_SLOTS] = {0};
    unsigned last_full[CHAIN_SLOTS] = {0}, last_write[CHAIN_SLOTS] = {0};
    for (unsigned i = 0; i < DUO_BUNDLES * BANDS; ++i) {
        unsigned slot = chain_slot(i), band = i % BANDS;
        unsigned start = chain_band_begin(band), bytes = band_size(band), offset = 0;
        assert(start + bytes <= SD_BYTES && bytes <= CHAIN_SLOT_BYTES);
        while (offset < bytes) {
            unsigned fragment = burst_size(CART_SCRATCH + start + offset, bytes - offset);
            assert(fragment && offset + fragment <= CHAIN_SLOT_BYTES);
            offset += fragment;
        }
        assert(chain_slot(i + 1) != slot);
        last_write[slot] = i;
        slot_size[slot] = bytes;
        if (bytes == CHAIN_SLOT_BYTES)
            last_full[slot] = i;
#ifdef SDOV_CHAIN_LENGTH
        if ((i + 1) % BANDS == 0) {
            unsigned experts = (i + 1) / BANDS, jobs = experts * DUO_JOBS;
            for (unsigned s = 0; s < CHAIN_SLOTS; ++s) {
                assert(last_write[s] == experts * BANDS - CHAIN_SLOTS + s);
                assert(last_full[s] == (experts - 1) * BANDS + GATE_BANDS - CHAIN_SLOTS + s);
                assert(slot_size[s] == DOWN_BYTES);
            }
            assert(!chain_jobs(experts, true, experts - 1, 20, jobs - 2, 1382, jobs));
            assert(!chain_jobs(experts, true, experts - 1, 27, jobs, 2448, jobs));
            if (experts > 1) {
                assert(chain_jobs(experts, true, experts - 2, 20, jobs - 13, 1382, jobs - 11) == 6);
                assert(chain_jobs(experts, true, experts - 2, 27, jobs - 11, 2448, jobs - 5) == 5);
            }
        }
#endif
    }
    for (unsigned slot = 0; slot < CHAIN_SLOTS; ++slot) {
        assert(last_write[slot] == 110 + slot);
        assert(last_full[slot] == 98 + slot);
        assert(slot_size[slot] == DOWN_BYTES);
    }
    puts("SDOV,HOST_CHAIN_SLOTS,bands=112,slots=2,bytes=52224,last=110/111,tail=98/99");
#ifdef SDOV_CHAIN_LENGTH
    const unsigned arms = sizeof(chain_lengths) / sizeof(chain_lengths[0]);
    for (unsigned i = 0; i < arms; ++i)
        assert(chain_lengths[i] == chain_lengths[arms - 1 - i] &&
               chain_lengths[i] == (i < DUO_BUNDLES ? i + 1 : arms - i));
    puts("SDOV,HOST_CHAIN_LENGTH,order=1/2/3/4/4/3/2/1,final_slots=exact,terminal_release=none");
#endif
#endif
#else
    puts("SDOV,HOST_DUO,bands=56,pi=74,jobs=22,dispatch=exact");
#endif
#if defined(SDOV_BRIDGE)
    unsigned sent = DUO_JOBS;
    assert(!slice_jobs(DUO_SINGLE, 9, SLICE_PREFIX_SECTORS - 1, 0));
    sent += slice_jobs(DUO_SINGLE, 9, SLICE_PREFIX_SECTORS, 0);
    assert(sent == 17);
    assert(!bridge_prefix(false, 27, 12, sent, EXTENT_SECTORS));
    assert(!bridge_prefix(true, 27, 11, sent, EXTENT_SECTORS));
    assert(!bridge_prefix(true, 27, 12, DUO_JOBS, EXTENT_SECTORS));
    assert(!bridge_prefix(true, 27, 12, sent, EXTENT_SECTORS - 1));
    assert(!bridge_prefix(true, 26, 12, sent, EXTENT_SECTORS));
    assert(!bridge_prefix(true, 55, 22, 22, EXTENT_SECTORS));
    assert(bridge_prefix(true, 27, 12, sent, EXTENT_SECTORS) ==
           burst_size(CART_SCRATCH, band_size(0)));
    assert(slice_jobs(DUO_SINGLE, 11, EXTENT_SECTORS, sent - DUO_JOBS) == 5);
    assert(slice_jobs(DUO_SINGLE, 12, EXTENT_SECTORS, sent - DUO_JOBS) == 5);
    puts("SDOV,HOST_BRIDGE,arms=4,hit=exact,miss=exact,publication=exact,guards=exact");
#ifdef SDOV_MID
    unsigned next = MID_FROM + 1 - BANDS;
    unsigned start = next * GATE_BYTES, end = start + GATE_BYTES;
    assert(DUO_JOBS + extent_job_fence(&extent_plans[HYBRID_PLAN], end) == MID_HEAD);
    assert(burst_size(CART_SCRATCH + start, end - start) == GATE_BYTES);
    assert(mid_candidate(33, 14, 17));
    assert(!mid_candidate(33, 15, 17) && !mid_candidate(33, 14, 14));
    assert(!mid_candidate(32, 14, 17) && !mid_candidate(34, 14, 17));
    puts("SDOV,HOST_MID,tile=6,from=33,to=34,head=15,bytes=52224,decision=exact");
#endif
#elif defined(SDOV_TAIL_RELEASE)
    for (unsigned i = 0; i < sizeof(tail_release_minimum) / sizeof(tail_release_minimum[0]); ++i) {
        uint32_t minimum = tail_release_minimum[i];
        uint32_t start = UINT32_MAX - 500;
        tail_release_clock clock = {.minimum = minimum, .eligible.band = -1, .last.band = -1, .release.band = -1};
        if (minimum) {
            assert(tail_release_idle(start, start, minimum, 2343) == 2343);
            assert(tail_release_idle(start, start + minimum - 1, minimum, 2343) == 1);
            assert(!tail_release_test(&clock, 27, start, start + 10));
            assert(!tail_release_test(&clock, 43, start, start + minimum - 1));
            assert(clock.eligible.band == 27 && clock.last.band == 43 && clock.deferred == 2);
            assert(clock.release.band == -1);
        }
        assert(tail_release_idle(start, start + minimum, minimum, 2343) == 0);
        assert(tail_release_test(&clock, 43, start, start + minimum));
        assert(clock.release.band == 43 && clock.release.count == start + minimum);
        if (!minimum)
            assert(clock.eligible.band == 43 && clock.last.band == -1 && clock.deferred == 0);
    }
    puts("SDOV,HOST_TAIL_RELEASE,arms=6,deadline=exact,idle=bounded,wrap=exact");
#elif defined(SDOV_CHAIN_ALL_HOT)
    for (unsigned b = 0; b < DUO_BUNDLES; ++b) {
        const unsigned base = chain_all_hot_cart(b);
        unsigned fragments = 0, offset = 0;
        for (unsigned band = 0; band < BANDS; ++band) {
            unsigned remaining = band_size(band);
            while (remaining) {
                const unsigned size = burst_size(base + offset, remaining);
                assert(size && size <= PI_LIMIT);
                assert((base + offset) % PI_PAGE + size <= PI_PAGE);
                offset += size;
                remaining -= size;
                ++fragments;
            }
        }
        assert(offset == SD_BYTES && fragments == 37);
    }
    puts("SDOV,HOST_CHAIN_ALL_HOT,windows=4,bands=112,pi=148,carry=108,jobs=0,guards=16");
#elif defined(SDOV_GATED_LOOK) && (defined(SDOV_WATCH) || defined(SDOV_CHAIN_BALANCE) || defined(SDOV_CHAIN_RESIDENT))
#if !defined(SDOV_CHAIN_PARTITION) || (defined(SDOV_CHAIN_RESIDENT) && defined(SDOV_CHAIN_WATCH))
    unsigned look_mask = 0, record_mask = 0;
    for (unsigned i = 0; i < 8; ++i) {
        look_mask |= (unsigned)gated_look_case(i) << i;
        record_mask |= (unsigned)gated_look_record(i) << i;
    }
    assert(look_mask == 0x66 && record_mask == 0x5a);
#endif
#ifdef SDOV_CHAIN_PARTITION
#ifdef SDOV_CHAIN_RESIDENT
    static const unsigned expected_prefix[] = {1424};
    static const unsigned partition_jobs[] = {10};
#elif defined(SDOV_CHAIN_BALANCE)
    static const unsigned expected_prefix[] = {1382, 1424, 1440};
    static const unsigned partition_jobs[] = {11, 10, 10};
#elif defined(SDOV_CHAIN_DISTINCT)
    static const unsigned expected_prefix[] = {1424, 1440};
    static const unsigned partition_jobs[] = {10, 10};
#elif defined(SDOV_CHAIN_PHASE)
    static const unsigned expected_prefix[] = {1424, 1440, 1456, 1484};
    static const unsigned partition_jobs[] = {10, 10, 10, 10};
#else
    static const unsigned expected_prefix[] = {1382, 1424, 1479};
    static const unsigned partition_jobs[] = {11, 10, 10};
#endif
    for (unsigned k = 0; k < CHAIN_PARTITION_PLANS; ++k) {
        const extent_plan *plan = &extent_plans[CHAIN_PARTITION_BASE + k];
        const unsigned jobs = plan->jobs, prefix = extent_sector(plan, SLICE_PREFIX_JOBS);
        assert(jobs == partition_jobs[k] && prefix == expected_prefix[k]);
        assert(extent_sector(plan, jobs) == EXTENT_SECTORS);
        for (unsigned b = 0; b + 1 < DUO_BUNDLES; ++b) {
            const unsigned base = (b + 1) * jobs, head = base - 2;
            assert(!chain_extent_jobs(DUO_BUNDLES, true, b, 20, head - 1, prefix, base, jobs, prefix));
            assert(!chain_extent_jobs(DUO_BUNDLES, true, b, 20, head, prefix - 1, base, jobs, prefix));
            assert(chain_extent_jobs(DUO_BUNDLES, true, b, 20, head, prefix, base, jobs, prefix) == 6);
            assert(!chain_extent_jobs(DUO_BUNDLES, true, b, 27, head, 2447, base + 6, jobs, prefix));
            assert(chain_extent_jobs(DUO_BUNDLES, true, b + 1, 0, head, 2448,
                                     base + 6, jobs, prefix) == jobs - 6);
        }
        assert(!chain_extent_jobs(DUO_BUNDLES, true, 3, 27, 4 * jobs, 2448, 4 * jobs, jobs, prefix));
    }
    const unsigned arms = sizeof(chain_partition_arms) / sizeof(chain_partition_arms[0]);
#ifdef SDOV_CHAIN_RESIDENT
#ifdef SDOV_CHAIN_WATCH
    assert(arms == 8);
#else
    assert(arms == 4);
#endif
    for (unsigned i = 0; i < arms; ++i)
        assert(chain_partition_arms[i] == COMPACT_PLAN);
#ifdef SDOV_CHAIN_WATCH
    puts("SDOV,HOST_CHAIN_RESIDENT,arms=8,jobs=10,prefix=1424,release=exact,record=0101/1010");
#else
    puts("SDOV,HOST_CHAIN_RESIDENT,arms=4,jobs=10,prefix=1424,release=exact,record=off");
#endif
#elif defined(SDOV_CHAIN_BALANCE)
    assert(arms == CHAIN_PARTITION_PLANS * BALANCE_BLOCK_CASES);
    for (unsigned i = 0; i < arms; ++i) {
        const unsigned block = i / BALANCE_BLOCK_CASES;
        const unsigned index = i % BALANCE_BLOCK_CASES;
        const unsigned rank = index < 3 ? index : 5 - index;
        assert(chain_partition_arms[i] == CHAIN_PARTITION_BASE + (block + rank) % CHAIN_PARTITION_PLANS);
    }
    puts("SDOV,HOST_CHAIN_BALANCE,arms=18,blocks=HCSSCH/CSHHSC/SHCCHS,jobs=11/10/10,"
         "prefix=1382/1424/1440,release=exact,record=off");
#else
    assert(arms == 2 * CHAIN_PARTITION_PLANS);
    for (unsigned i = 0; i < arms; ++i)
        assert(chain_partition_arms[i] == CHAIN_PARTITION_BASE + (i < CHAIN_PARTITION_PLANS ? i : arms - 1 - i));
#ifdef SDOV_CHAIN_DISTINCT
    static uint8_t next_oracle[SD_BYTES];
    memcpy(next_oracle, prefill_data, SD_BYTES);
    for (unsigned sector = 144; sector < EXTENT_SECTORS; ++sector)
        next_oracle[sector * SECTOR_BYTES] ^= 1;
    unsigned equal[CHAIN_PARTITION_PLANS][DUO_JOBS] = {0};
    assert(partition_compare_oracles(prefill_data, next_oracle, equal) == 1);
    assert(equal[0][0] == 144 && equal[1][0] == 144);
    for (unsigned k = 0; k < CHAIN_PARTITION_PLANS; ++k)
        for (unsigned job = 1; job < partition_jobs[k]; ++job)
            assert(!equal[k][job]);
    next_oracle[0] ^= 1;
    assert(partition_compare_oracles(next_oracle, prefill_data, equal) == 0);
    assert(equal[0][0] == 143 && equal[1][0] == 143);
    puts("SDOV,HOST_CHAIN_DISTINCT,arms=4,offsets=9792/12240/14688/17136,head=8,"
         "jobs=10,prefix=1424/1440,release=exact,record=1111,whole_descriptor=exact");
#elif defined(SDOV_CHAIN_PHASE)
    puts("SDOV,HOST_CHAIN_PHASE,arms=8,jobs=10,prefix=1424/1440/1456/1484,release=exact,record=11111111");
#else
    puts("SDOV,HOST_CHAIN_PARTITION,arms=6,jobs=11/10/10,prefix=1382/1424/1479,release=exact,record=111111");
#endif
#endif
#elif defined(SDOV_CHAIN_TILE) && defined(SDOV_CHAIN_WATCH)
    puts("SDOV,HOST_CHAIN_TILE_WATCH,arms=8,band=0,chain=always,tile=0110/0110,record=0101/1010");
#elif defined(SDOV_CHAIN_WATCH)
    puts("SDOV,HOST_CHAIN_WATCH,arms=8,band=0,chain=0110/0110,record=0101/1010");
#else
    puts("SDOV,HOST_GATED_LOOK_WATCH,arms=8,look=0110/0110,record=0101/1010");
#endif
#endif
#ifdef SDOV_SLICE
    assert(hybrid_prefix[SLICE_PREFIX_JOBS] == SLICE_PREFIX_SECTORS);
    assert(!slice_jobs(DUO_SINGLE, 8, 1382, 0));
    assert(!slice_jobs(DUO_SINGLE, 9, 1381, 0));
    assert(slice_jobs(DUO_SINGLE, 9, 1382, 0) == 6);
    assert(!slice_jobs(DUO_SINGLE, 9, 2447, 6));
    assert(slice_jobs(DUO_SINGLE, 9, 2448, 6) == 5);
    assert(!slice_jobs(DUO_SINGLE, 11, 2448, 11));
    assert(slice_jobs(DUO_EARLY, 9, 0, 0) == 11);
    puts("SDOV,HOST_SLICE,prefix=6,tail=5,ack_fences=1382/2448,dispatch=exact");
    /* Fresh single-slot B has never been the destination of a cart prefill. */
    uint8_t cold[SECTOR_BYTES + 32] = {0};
    uint8_t *cold_b = cold + 16;
    assert(guard_errors(cold_b, SECTOR_BYTES) == 32);
    duo_poison_destination(cold_b, prefill_data, SECTOR_BYTES);
    assert(!guard_errors(cold_b, SECTOR_BYTES));
    for (unsigned i = 0; i < SECTOR_BYTES; ++i)
        assert((cold_b[i] ^ prefill_data[i]) == 0xff);
    puts("SDOV,HOST_SLICE_GUARDS,cold_bad=32,prepared_bad=0,poison=exact");
#endif
#endif
#endif
#ifdef SDOV_RSP
    prepare_rsp_consumer();
#ifdef SDOV_RSP_RESIDENT
    unsigned rsp_bad = rsp_resident_suite();
#elif defined(SDOV_RSP_CACHE)
    unsigned rsp_bad = rsp_cache_suite();
#else
    unsigned rsp_bad = rsp_smoke();
#endif
#ifdef SDOV_CHAIN_TILE
    rsp_bad += rsp_chain_tile_smoke();
#elif defined(SDOV_GATED)
    rsp_bad += rsp_gated_smoke();
#endif
    printf("SDOV,RSP_SMOKE,bands=28,logits=1792,errors=%u\n", rsp_bad);
    return rsp_bad != 0;
#else
    return 0;
#endif
}

#else

#include <libdragon.h>
#include <fatfs/ff.h>
#include <malloc.h>
#include "../common/t64_status.h"
#include "../crash_recovery.h"
#include "../sc64aux.h"

#ifdef SDOV_RSP
#include "q8_sd_rsp.inc"
#ifdef SDOV_GATED
#include "q8_sd_gated.inc"
static unsigned rsp_gate_bad[DUO_BUNDLES];
#endif
#ifdef SDOV_DUO
static float rsp_logits[DUO_BANDS][RSP_ROWS];
static unsigned rsp_bad[DUO_BANDS];
#else
static float rsp_logits[BANDS][RSP_ROWS];
static unsigned rsp_bad[BANDS];
#endif
#endif

#define ROM_PI 0x10000000u
#define PI_REG(offset) (*(volatile uint32_t *)(0xa4600000u + (offset)))
#define CART_REG(addr) (*(volatile uint32_t *)(0xa0000000u + (addr)))
enum {
    FAST_CTL = 0x1fff0040, SL_CTL = 0x1fff0050, SL_TAIL = 0x1fff0054, SL_RING = 0x1fff0800,
    FW_STATUS = 0x1fff0000, FW_ARG0 = 0x1fff0004, FW_ARG1 = 0x1fff0008,
    LIST_ON = 1u << 31, LIST_ERROR = 1u << 30, LIST_BUSY = 1u << 15,
#ifdef SDOV_CONSUMER
    RECORD_CAPACITY = 1536,
#elif defined(SDOV_DUO)
    RECORD_CAPACITY = 4096,
#else
    RECORD_CAPACITY = 512,
#endif
};

typedef struct {
    uint32_t start, end;
#if defined(SDOV_CONSUMER) || defined(SDOV_DUO)
    uint32_t status;
#endif
} span;
#ifndef SDOV_ENGINE
typedef enum { PUB, HEAD, PI_EXPERT, PI_BACKGROUND
#ifdef SDOV_RSP
               , RSP_CONSUME
#endif
#ifdef SDOV_GATED
               , GATE_PREP
#endif
#ifdef SDOV_RSP_LOOKAHEAD
               , PI_LOOKAHEAD
#endif
#ifdef SDOV_CONSUMER
               , CONSUME, IDLE
#endif
#ifdef SDOV_JOIN
               , JOIN
#endif
} event_kind;
typedef struct {
    span time;
    unsigned first, n, offset, part;
    event_kind kind;
#ifdef SDOV_CHAIN_SLOTS
    const uint8_t *ram;
#endif
#ifdef SDOV_RSP_LOOKAHEAD
    span look_launch, look_join;
    uint32_t look_status;
    bool look_ok;
#endif
#ifdef SDOV_CONSUMER
    span outer;
    uint32_t sum, scan;
    bool ok;
#ifdef SDOV_JOIN
    uint32_t launched, wait_start;
#endif
#endif
} event;
typedef struct {
    uint32_t start, end, issue, observe;
    unsigned used, polls;
    bool overflow;
#ifdef SDOV_RETIRE
    bool dense_poll, probed;
    unsigned first_poll, extra_polls, before_head, after_head;
    uint32_t pi_state, probe_begin, probe_end;
#endif
#ifdef SDOV_RSP_LOOKAHEAD
    bool lookahead;
#endif
#if defined(SDOV_RSP_LIVE) || defined(SDOV_RSP_CACHE)
    int (*reduce)(const uint8_t *, unsigned, float *);
#endif
#ifdef SDOV_CONSUMER
    unsigned empty, empty_omitted;
    uint32_t empty_omitted_count;
    bool consume;
#ifdef SDOV_JOIN
    bool overlap;
#endif
#endif
} case_result;

static event events[RECORD_CAPACITY];
#endif
static _Alignas(16) uint32_t ring[4 * RING_SLOTS];
#ifndef SDOV_DUO
static uint8_t *oracle, *expert, *background;
#endif
static uint32_t boot_timing[4];
static bool timing_tuned, list_active, fast_armed;
#if defined(SDOV_ENGINE) || defined(SDOV_WATCH)
enum { ENGINE_TRACE = 0x1fff001c, ENGINE_DATA = 0x1ffe1000 };
static bool engine_recording;
#endif
#ifdef SDOV_CADENCE
static unsigned background_stride;
_Static_assert(RECORD_CAPACITY >= 2 * JOBS + 37 + BACKGROUND_BYTES / 16384,
               "capture must fit even if every job gets its own publication and observation");
#endif
#ifdef SDOV_CONSUMER
static uint32_t band_checksums[BANDS];
_Static_assert(RECORD_CAPACITY > 2 * JOBS + 37 + BACKGROUND_BYTES / 16384 + BANDS + 2 * EMPTY_LIMIT,
               "include capped empty polls and idle intervals plus one failed record");
#endif

static inline uint32_t stamp(void)
{
    uint32_t v;
#if defined(SDOV_RSP) || defined(SDOV_RESTART)
    uint32_t raw;
    __asm__ volatile(".set push\n\t.set noreorder\n\tmfc0 %0,$9\n\tnop\n\tnop\n\t"
                     "or %1,%0,$0\n\t.set pop" : "=&r"(raw), "=r"(v) :: "memory");
#else
    __asm__ volatile(".set push\n\t.set noreorder\n\tmfc0 %0,$9\n\tnop\n\tnop\n\t.set pop"
                     : "=r"(v) :: "memory");
#endif
    return v;
}

static bool pi_idle(void)
{
    uint32_t start = stamp();
    while (*PI_STATUS & 3) {
        if (stamp() - start >= TICKS_FROM_MS(50))
            return false;
    }
    return true;
}

static bool select_timing(bool tuned)
{
    if (!pi_idle())
        return false;
    if (timing_tuned != tuned) {
        static const uint32_t fast_timing[] = {0x28, 0, 15, 0};
        const uint32_t *values = tuned ? fast_timing : boot_timing;
        for (unsigned i = 0; i < 4; ++i)
            PI_REG(0x14 + 4 * i) = values[i];
        timing_tuned = tuned;
    }
    return true;
}

static bool cart_write(uint32_t addr, uint32_t val)
{
    if (!select_timing(false))
        return false;
    CART_REG(addr) = val;
    return pi_idle();
}

static bool cart_read(uint32_t addr, uint32_t *val)
{
    if (!select_timing(false))
        return false;
    *val = CART_REG(addr);
    return pi_idle();
}

static bool dma(const volatile void *ram, uint32_t cart, unsigned size, bool input,
                bool tuned, span *time)
{
    if (!select_timing(tuned))
        return false;
    time->start = stamp();
    *PI_DRAM_ADDR = (uintptr_t)ram & 0x1fffffffu;
    *PI_CART_ADDR = cart;
    MEMORY_BARRIER();
    if (input)
        *PI_WR_LEN = size - 1;
    else
        *PI_RD_LEN = size - 1;
    bool idle = pi_idle();
    time->end = stamp();
#ifdef SDOV_CONSUMER
    time->status = *PI_STATUS;
    bool ok = idle && !(time->status & 7);
#else
    bool ok = idle && !(*PI_STATUS & 4);
#endif
    *PI_STATUS = ok ? 2 : 3;
    return ok;
}

#ifdef SDOV_RSP_LOOKAHEAD
static bool launch_expert_lookahead(event *e, const volatile void *ram)
{
    e->look_launch.start = stamp();
    if (!select_timing(true) || (*PI_STATUS & 7))
        return false;
    *PI_DRAM_ADDR = (uintptr_t)ram & 0x1fffffffu;
    *PI_CART_ADDR = ROM_PI + e->offset;
    MEMORY_BARRIER();
    e->time.start = stamp();
    *PI_WR_LEN = e->n - 1;
    MEMORY_BARRIER();
    e->look_launch.end = stamp();
    return true;
}

static bool join_expert_lookahead(event *e)
{
    e->look_join.start = stamp();
    bool idle = pi_idle();
    e->look_status = *PI_STATUS;
    e->look_ok = idle && !(e->look_status & 7);
    *PI_STATUS = e->look_ok ? 2 : 3;
    MEMORY_BARRIER();
    e->look_join.end = stamp();
    e->time.end = e->look_join.end;
    return e->look_ok;
}
#endif

static bool stop_and_disarm(void)
{
#if defined(SDOV_ENGINE) || defined(SDOV_WATCH)
    if (engine_recording) {
        if (!cart_write(ENGINE_TRACE, 0x54000000u))
            return false;
        engine_recording = false;
    }
#endif
    if (list_active) {
        uint32_t status, start = stamp();
        if (!cart_write(SL_CTL, 0))
            return false;
        do {
            if (!cart_read(SL_CTL, &status) || stamp() - start >= TICKS_FROM_MS(500))
                return false;
        } while (status & (LIST_ON | LIST_BUSY));
        list_active = false;
        wait_ticks(TICKS_FROM_MS(5));
    }
    if (fast_armed) {
        uint32_t fast;
        if (!cart_write(FAST_CTL, 0x53430000u) ||
            !cart_read(FAST_CTL, &fast) || (fast >> 16) != 0x5b00)
            return false;
        fast_armed = false;
    }
    return select_timing(false);
}

static void recovery_disarm(void)
{
    if (!stop_and_disarm()) {
        *PI_STATUS = 3;
        if (!stop_and_disarm())
            for (;;) wait_ms(10);
    }
}

static bool open_empty_list(void)
{
    uint32_t status;
    list_active = true;
    return cart_write(SL_CTL, 0x5353u) &&
           cart_read(SL_CTL, &status) && status == LIST_ON;
}

static bool firmware_sd_op(unsigned operation, uint32_t *result)
{
    uint32_t status, start = stamp();
    if (!cart_read(FW_STATUS, &status) || (status & (1u << 31)) ||
        !cart_write(FW_ARG0, 0) || !cart_write(FW_ARG1, operation) ||
        !cart_write(FW_STATUS, 'i'))
        return false;
    do {
        if (!cart_read(FW_STATUS, &status) || stamp() - start >= TICKS_FROM_MS(250))
            return false;
    } while (status & (1u << 31));
    return !(status & (1u << 30)) && (!result || cart_read(FW_ARG1, result));
}

#ifdef SDOV_EXTENT
#ifndef SDOV_RESTART
static const extent_plan *active_extent;
#endif

static bool prefill_fw_wait(void)
{
    uint32_t status, start = stamp();
    do {
        if (!cart_read(FW_STATUS, &status) || stamp() - start >= TICKS_FROM_MS(250))
            return false;
    } while (status & (1u << 31));
    return !(status & (1u << 30));
}

static bool prefill_scratch(const char *name, uint32_t lba, unsigned source_sector
#ifdef SDOV_DUO
                            , unsigned bundle, const uint8_t *oracle, uint8_t *expert
#elif defined(SDOV_PHASE_CROSS)
                            , unsigned cart
#endif
                            )
{
#ifdef SDOV_DUO
    const unsigned cart = duo_cart[bundle];
#elif !defined(SDOV_PHASE_CROSS)
    const unsigned cart = CART_SCRATCH;
#endif
    const uint32_t source_lba = lba + source_sector;
    const uint8_t *source = oracle + source_sector * SECTOR_BYTES;
    bool ok = !list_active && !fast_armed && select_timing(false);
    unsigned reads = 0, bad = 0;
#ifdef SDOV_PHASE_CROSS
    unsigned pi_reads = 0;
#endif
    set_guards(expert, SD_BYTES);
    for (unsigned sector = 0; ok && sector < EXTENT_SECTORS; sector += PREFILL_SECTORS) {
        unsigned n = EXTENT_SECTORS - sector;
        if (n > PREFILL_SECTORS)
            n = PREFILL_SECTORS;
        unsigned offset = sector * SECTOR_BYTES;
        const unsigned bytes = n * SECTOR_BYTES;
        for (unsigned i = 0; i < bytes; ++i)
            expert[offset + i] = oracle[offset + i];
        disable_interrupts();
        span receipt;
        ok = prefill_fw_wait() && cart_write(FW_ARG0, source_lba) &&
             cart_write(FW_ARG1, 0) && cart_write(FW_STATUS, 'I') && prefill_fw_wait() &&
             cart_write(FW_ARG0, ROM_PI + cart + offset) &&
             cart_write(FW_ARG1, n) && cart_write(FW_STATUS, 's') && prefill_fw_wait();
#ifdef SDOV_PHASE_CROSS
        for (unsigned done = 0; ok && done < bytes;) {
            const unsigned addr = cart + offset + done;
            const unsigned size = burst_size(addr, bytes - done);
            ok = dma(expert + offset + done, ROM_PI + addr, size, true, false, &receipt);
            done += size;
            pi_reads += ok;
        }
#else
        ok = ok &&
             dma(expert + offset, ROM_PI + cart + offset, bytes, true, false, &receipt);
#endif
        enable_interrupts();
        if (!ok)
            break;
        ++reads;
        for (unsigned i = 0; i < bytes; ++i)
            bad += expert[offset + i] != source[i];
    }
    bad += guard_errors(expert, SD_BYTES);
    ok = ok && !bad;
    debugf("SDOV,PREFILL,case=%s,"
#ifdef SDOV_DUO
           "bundle=%c,"
#endif
           "source_lba=%lu,sectors=%u,chunk=%u,tail=%u,reads=%u,"
#ifdef SDOV_PHASE_CROSS
           "cart=0x%08x,pi_reads=%u,"
#endif
           "bad=%u,ok=%d\n",
           name,
#ifdef SDOV_DUO
#ifdef SDOV_CHAIN_HOT
           'b',
#elif defined(SDOV_CHAIN_DISTINCT)
           'c' + bundle,
#else
           'a' + bundle,
#endif
#endif
           (unsigned long)source_lba, EXTENT_SECTORS, PREFILL_SECTORS,
           EXTENT_SECTORS % PREFILL_SECTORS, reads,
#ifdef SDOV_PHASE_CROSS
           cart, pi_reads,
#endif
           bad, ok);
    return ok;
}
#endif

#if defined(SDOV_WINDOW) && (!defined(SDOV_DUO) || defined(SDOV_CHAIN_DISTINCT))
/* Bind just this file window to a contiguous span of physical sectors. */
static bool window_lba(FIL *file, unsigned offset, uint32_t *lba)
{
    const FATFS *fs = file->obj.fs;
    const unsigned csize = fs->csize;
    if (!csize || file->obj.sclust < 2 || f_size(file) < offset + SD_BYTES)
        return false;
#if FF_MAX_SS != FF_MIN_SS
    if (fs->ssize != SECTOR_BYTES)
        return false;
#else
    _Static_assert(FF_MAX_SS == SECTOR_BYTES, "SD extent requires 512-byte sectors");
#endif
    const unsigned cluster_bytes = csize * SECTOR_BYTES;
    uint32_t first = 0;
    for (unsigned cluster = 0, sample_offset = offset;
         sample_offset < offset + SD_BYTES;
         sample_offset = window_cluster_sample(offset, ++cluster, cluster_bytes)) {
        uint8_t sample;
        UINT got;
        if (f_lseek(file, sample_offset) != FR_OK ||
            f_read(file, &sample, 1, &got) != FR_OK || got != 1 ||
            file->clust < 2 || file->clust >= fs->n_fatent)
            return false;
        if (cluster == 0)
            first = file->clust;
        if ((uint64_t)first + cluster != file->clust)
            return false;
    }
    uint64_t start = (uint64_t)fs->database + (uint64_t)(first - 2) * csize +
                     (offset % cluster_bytes) / SECTOR_BYTES;
    if (start + EXTENT_SECTORS > (1ull << 32))
        return false;
    *lba = (uint32_t)start;
    return true;
}
#endif

/* Use the ordinary file read to obtain independent MCU/firmware reference
 * bytes. The cluster walk binds raw descriptor sectors to that same file. */
#ifndef SDOV_DUO
static const char *prepare_oracle(uint32_t *lba
#ifdef SDOV_WINDOW
                                  , unsigned read_offset
#endif
                                  )
{
    FIL file;
    if (f_open(&file, "Tensor64 N1.z64", FA_READ) != FR_OK)
        return "file_open";
    const char *reason = "extent";
#ifdef SDOV_WINDOW
    uint32_t start;
    if (!window_lba(&file, read_offset, &start))
        goto finish;
#else
    FATFS *fs = file.obj.fs;
    unsigned csize = fs->csize;
    uint32_t first = file.obj.sclust;
    if (!csize || first < 2 || f_size(&file) < SD_BYTES)
        goto finish;
#if FF_MAX_SS != FF_MIN_SS
    if (fs->ssize != SECTOR_BYTES)
        goto finish;
#else
    _Static_assert(FF_MAX_SS == SECTOR_BYTES, "SD extent requires 512-byte sectors");
#endif
    unsigned cluster_bytes = csize * SECTOR_BYTES;
    unsigned clusters = (SD_BYTES + cluster_bytes - 1) / cluster_bytes;
    uint64_t start = (uint64_t)fs->database + (uint64_t)(first - 2) * csize;
    if ((uint64_t)first + clusters > fs->n_fatent || start + JOBS * JOB_SECTORS > (1ull << 32))
        goto finish;
    for (unsigned i = 0; i < clusters; ++i) {
        uint8_t sample;
        UINT got;
        if (f_lseek(&file, i * cluster_bytes) != FR_OK ||
            f_read(&file, &sample, 1, &got) != FR_OK || got != 1 ||
            file.clust != first + i)
            goto finish;
    }
    const unsigned read_offset = 0;
#endif
    reason = "oracle_read";
    UINT got;
    if (f_lseek(&file, read_offset) == FR_OK && f_read(&file, oracle, SD_BYTES, &got) == FR_OK &&
        got == SD_BYTES) {
        *lba = (uint32_t)start;
        reason = NULL;
    }
finish:
    if (f_close(&file) != FR_OK)
        reason = "file_close";
    return reason;
}
#endif

#if defined(SDOV_ENGINE) || defined(SDOV_WATCH)
#include "q8_sd_engine.inc"
#endif
#ifndef SDOV_ENGINE
static bool add_event(case_result *r, event e)
{
    if (r->used == RECORD_CAPACITY) {
        r->overflow = true;
        return false;
    }
    events[r->used++] = e;
    return true;
}

static bool publish(case_result *r, uint32_t lba, unsigned sent, unsigned jobs
#ifdef SDOV_DUO
                    , unsigned bundle
#ifdef SDOV_SLICE
                    , unsigned cart
#endif
#endif
                    )
{
    span elapsed = {.start = stamp()};
    volatile uint32_t *words = UncachedAddr(ring);
#ifdef SDOV_EXTENT
#ifdef SDOV_DUO
#ifdef SDOV_CHAIN_HOT
    const unsigned base_job = (bundle - 1) * DUO_JOBS;
#elif defined(SDOV_CHAIN_PARTITION)
    const unsigned base_job = bundle * active_extent->jobs;
#else
    const unsigned base_job = bundle * DUO_JOBS;
#endif
#ifndef SDOV_SLICE
    const unsigned cart = duo_cart[bundle];
#endif
#else
    const unsigned base_job = 0, cart = CART_SCRATCH;
#endif
    unsigned sector = extent_sector(active_extent, sent - base_job);
#endif
    for (unsigned j = sent; j < sent + jobs; ++j) {
        unsigned slot = j % RING_SLOTS;
#ifdef SDOV_EXTENT
        unsigned next = extent_sector(active_extent, j + 1 - base_job);
        unsigned sectors = next - sector;
        words[4 * slot] = extent_dat_command(sectors);
        words[4 * slot + 1] = cart + sector * SECTOR_BYTES;
        words[4 * slot + 2] = sectors * SECTOR_BYTES;
        words[4 * slot + 3] = lba + sector;
        sector = next;
#else
        words[4 * slot] = (JOB_SECTORS - 1) << 4 | 5;
        words[4 * slot + 1] = CART_SCRATCH + j * JOB_BYTES;
        words[4 * slot + 2] = JOB_BYTES;
        words[4 * slot + 3] = lba + j * JOB_SECTORS;
#endif
    }
    MEMORY_BARRIER();
    for (unsigned first = sent; first < sent + jobs;) {
        unsigned slot = first % RING_SLOTS;
        unsigned contiguous = RING_SLOTS - slot;
        unsigned left = sent + jobs - first;
        if (contiguous > left)
            contiguous = left;
        span transfer;
        if (!dma(words + 4 * slot, SL_RING + 16 * slot, 16 * contiguous, false, false, &transfer))
            return false;
        first += contiguous;
    }
    if (!cart_write(SL_TAIL, (sent + jobs) % RING_SLOTS))
        return false;
    elapsed.end = stamp();
    r->issue += elapsed.end - elapsed.start;
    return add_event(r, (event){.time = elapsed, .first = sent, .n = jobs, .kind = PUB});
}

static bool poll(case_result *r, unsigned *observed, unsigned sent)
{
#ifdef SDOV_CONSUMER
    uint32_t status = 0;
#else
    uint32_t status;
#endif
    span elapsed = {.start = stamp()};
    bool ok = cart_read(SL_CTL, &status);
    elapsed.end = stamp();
    ++r->polls;
    r->observe += elapsed.end - elapsed.start;
#ifdef SDOV_CONSUMER
    unsigned first = *observed;
    unsigned count = head_advance(first, status);
    ok = ok && (status & LIST_ON) && !(status & LIST_ERROR) &&
         count <= sent - first && (status & 63) == sent % RING_SLOTS;
    if (ok && !count && ++r->empty > EMPTY_LIMIT) {
        ++r->empty_omitted;
        r->empty_omitted_count += elapsed.end - elapsed.start;
        return true;
    }
    if (ok)
        *observed += count;
    elapsed.status = status;
    return add_event(r, (event){.time = elapsed, .first = first, .n = ok ? count : 0,
                                .offset = (status >> 16) & 63, .part = sent, .kind = HEAD, .ok = ok}) && ok;
#else
    if (!ok || !(status & LIST_ON) || (status & LIST_ERROR))
        return false;
    unsigned first = *observed;
    unsigned count = head_advance(first, status);
    if (count > sent - first || (status & 63) != sent % RING_SLOTS)
        return false;
#ifdef SDOV_SCAN
    /* Retain non-advancing reads too, without issuing any additional MMIO. */
    if (r->polls > ENGINE_POLLS) {
        r->overflow = true;
        return false;
    }
    engine_log[r->polls-1] = (engine_poll){elapsed, status};
#endif
    *observed += count;
#ifdef SDOV_DUO
    elapsed.status = status;
    return add_event(r, (event){.time = elapsed, .first = first, .n = count, .offset = *observed,
                                .part = sent, .kind = HEAD});
#else
    return !count || add_event(r, (event){.time = elapsed, .first = first, .n = count,
                                         .offset = (status >> 16) & 63, .kind = HEAD});
#endif
#endif
}

#ifdef SDOV_CONSUMER
static bool capture_pi(case_result *r, event e, void *dest)
{
    e.outer.start = stamp();
    e.ok = dma(dest, ROM_PI + e.offset, e.n, true, true, &e.time);
    e.outer.end = stamp();
    return add_event(r, e) && e.ok;
}

#ifdef SDOV_JOIN
static __attribute__((noinline)) event checksum_event(unsigned band, unsigned end)
#else
static bool consume_band(case_result *r, unsigned band, unsigned end)
#endif
{
    unsigned bytes = band_size(band);
    unsigned offset = end - bytes;
    volatile uint32_t *cached = CachedAddr(expert + offset);
    event e = {.kind = CONSUME, .first = band, .n = bytes, .offset = offset};
    e.time.start = stamp();
    /* PI and the poison fill use the uncached alias. This alias is read-only. */
    data_cache_hit_invalidate(cached, bytes);
    e.scan = stamp();
    e.sum = sum_words(cached, bytes);
    e.time.end = stamp();
#ifdef SDOV_JOIN
    return e;
}

/* Both arms move the same background burst to the same scheduling point.
 * No register access to the cart, list or timing controls between launch and
 * join. The DMA destination is the uncached background allocation. Only the
 * completed, disjoint expert allocation is read by checksum_event(). */
static __attribute__((noinline)) bool join_band(case_result *r, unsigned band,
                                                unsigned end, unsigned pos)
{
    event e = {.kind = JOIN, .first = pos / JOIN_BYTES, .part = band,
               .offset = background_offset(pos), .n = JOIN_BYTES};
    event cpu;
    e.outer.start = stamp();
    if (!select_timing(true))
        return false;
    e.time.start = stamp();
    *PI_DRAM_ADDR = (uintptr_t)(background + pos) & 0x1fffffffu;
    *PI_CART_ADDR = ROM_PI + e.offset;
    MEMORY_BARRIER();
    *PI_WR_LEN = JOIN_BYTES - 1;
    e.launched = stamp();
    if (r->overlap)
        cpu = checksum_event(band, end);
    e.wait_start = stamp();
    bool idle = pi_idle();
    e.time.end = stamp();
    e.time.status = *PI_STATUS;
    e.ok = idle && !(e.time.status & 7);
    *PI_STATUS = e.ok ? 2 : 3;
    e.outer.end = stamp();
    if (!e.ok)
        return false;
    if (!r->overlap)
        cpu = checksum_event(band, end);
    return add_event(r, e) && add_event(r, cpu);
#else
    return add_event(r, e);
#endif
}

static unsigned calibrate_consumer(void)
{
    unsigned errors = 0, offset = 0;
    for (unsigned band = 0; band < BANDS; ++band) {
        unsigned bytes = band_size(band);
        volatile uint32_t *cached = CachedAddr(oracle + offset);
        data_cache_hit_invalidate(cached, bytes);
        disable_interrupts();
        uint32_t expected = sum_words(cached, bytes);
        uint32_t lo = stamp();
        uint32_t sum = sum_words(cached, bytes);
        uint32_t hi = stamp();
        enable_interrupts();
        band_checksums[band] = expected;
        debugf("SDOV,CONSUMER_CAL,band=%u,offset=0x%08x,bytes=%u,lo=%lu,hi=%lu,sum=0x%08lx,ok=%d\n",
               band, offset, bytes, (unsigned long)lo, (unsigned long)hi,
               (unsigned long)sum, sum == expected);
        errors += sum != expected;
        offset += bytes;
    }
    return errors;
}
#endif

#ifdef SDOV_RETIRE
enum { QUIET_AT = 2450000, SINGLE_AT = 2597300, DENSE_AT = 2588000, STOP_AT = 2597800 };

/* Enter only at the outer dispatch boundary, after any outstanding PI join.
 * Keep a skipped or late opportunity in the record. The hold deliberately
 * displaces useful work, so this target measures visibility only. */
static bool probe_release(case_result *r, unsigned *observed, unsigned sent)
{
    r->probed = true;
    r->probe_begin = stamp();
    r->before_head = *observed;
    r->first_poll = r->polls;
    r->pi_state = *PI_STATUS;
    unsigned target = r->dense_poll ? DENSE_AT : SINGLE_AT;
    if (*observed < sent && !(r->pi_state & 7) && r->probe_begin - r->start < target) {
        while (stamp() - r->start < target) {}
        do {
            if (!poll(r, observed, sent))
                return false;
        } while (r->dense_poll && *observed < sent && stamp() - r->start < STOP_AT);
    }
    r->probe_end = stamp();
    r->extra_polls = r->polls - r->first_poll;
    r->after_head = *observed;
    return true;
}
#endif

#ifndef SDOV_DUO
static bool run_case(case_result *r, uint32_t lba, bool full, unsigned bg_bytes)
{
    unsigned observed = 0, sent = 0, band = 0, part = 0;
    unsigned offset = 0, band_end = band_size(0), bg = 0;
#ifdef SDOV_EXTENT
    unsigned total_jobs = active_extent->jobs;
    unsigned fence = full ? total_jobs : extent_job_fence(active_extent, band_end);
#else
    const unsigned total_jobs = JOBS;
#endif
    r->start = stamp();
    while (observed < total_jobs || band < BANDS || bg < bg_bytes) {
#ifdef SDOV_RSP_LOOKAHEAD
        bool poll_after_pi = true;
#endif
#if defined(SDOV_CONSUMER) || defined(SDOV_RSP)
        unsigned finished = BANDS;
#endif
        if (stamp() - r->start >= TICKS_FROM_MS(2500))
            return false;
#ifdef SDOV_RETIRE
        if (!r->probed && stamp() - r->start >= QUIET_AT && !probe_release(r, &observed, sent))
            return false;
#endif
        unsigned jobs = jobs_to_send(sent, observed, total_jobs);
        if (jobs && !publish(r, lba, sent, jobs))
            return false;
        sent += jobs;
#ifdef SDOV_EXTENT
        if (band < BANDS && observed >= fence) {
#else
        if (band < BANDS && observed >= releases_at(band_end, full)) {
#endif
#ifdef SDOV_RSP_LOOKAHEAD
            /* A fully carried band needs neither a second PI nor its poll. */
            poll_after_pi = offset != band_end;
            if (poll_after_pi) {
#endif
            unsigned cart_offset = CART_SCRATCH + offset;
            unsigned n = burst_size(cart_offset, band_end - offset);
            event e = {.kind = PI_EXPERT, .first = band, .part = part, .offset = cart_offset, .n = n};
#ifdef SDOV_CONSUMER
            if (!capture_pi(r, e, expert + offset))
#else
            if (!dma(expert + offset, ROM_PI + cart_offset, n, true, true, &e.time) || !add_event(r, e))
#endif
                return false;
            offset += n;
            ++part;
#ifdef SDOV_RSP_LOOKAHEAD
            }
#endif
            if (offset == band_end) {
#if defined(SDOV_CONSUMER) || defined(SDOV_RSP)
                finished = band;
#endif
                if (++band < BANDS) {
                    band_end += band_size(band);
#ifdef SDOV_EXTENT
                    if (!full)
                        fence = extent_job_fence(active_extent, band_end);
#endif
                }
                part = 0;
            }
        } else if (bg < bg_bytes) {
#ifdef SDOV_CADENCE
            event e = {.kind = PI_BACKGROUND, .first = bg / background_stride,
                       .offset = background_offset(bg), .n = background_stride};
#else
            event e = {.kind = PI_BACKGROUND, .first = bg / PI_LIMIT, .offset = ROM_OFFSET, .n = PI_LIMIT};
#endif
#ifdef SDOV_CONSUMER
            if (!capture_pi(r, e, background + bg))
#else
            if (!dma(background + bg, ROM_PI + e.offset, e.n, true, true, &e.time) || !add_event(r, e))
#endif
                return false;
            bg += e.n;
        } else {
#ifdef SDOV_CONSUMER
            if (band == 0 && part == 0 && r->empty < EMPTY_LIMIT) {
                event e = {.kind = IDLE, .time.start = stamp()};
                wait_ticks(TICKS_FROM_US(50));
                e.time.end = stamp();
                if (!add_event(r, e))
                    return false;
            } else
#endif
            wait_ticks(TICKS_FROM_US(50));
        }
#ifdef SDOV_RSP_LOOKAHEAD
        if (poll_after_pi && observed < sent && !poll(r, &observed, sent))
#else
        if (observed < sent && !poll(r, &observed, sent))
#endif
            return false;
#ifdef SDOV_JOIN
        if (finished != BANDS) {
            if (can_join(bg, bg_bytes)) {
                if (!join_band(r, finished, offset, bg))
                    return false;
                bg += JOIN_BYTES;
                if (observed < sent && !poll(r, &observed, sent))
                    return false;
            } else if (!add_event(r, checksum_event(finished, offset))) {
                return false;
            }
        }
#elif defined(SDOV_CONSUMER)
        if (r->consume && finished != BANDS && !consume_band(r, finished, offset))
            return false;
#elif defined(SDOV_RSP)
        if (finished != BANDS) {
#ifdef SDOV_RSP_LOOKAHEAD
            bool launched = r->lookahead && band < BANDS && observed >= fence;
            event look;
            if (launched) {
                look = (event){.kind = PI_LOOKAHEAD, .first = band, .part = 0,
                               .offset = CART_SCRATCH + offset,
                               .n = lookahead_bytes(offset, band_end)};
                if (!launch_expert_lookahead(&look, expert + offset))
                    return false;
            }
#endif
            unsigned bytes = band_size(finished);
            event e = {.kind = RSP_CONSUME, .first = finished, .n = bytes, .offset = offset - bytes};
            const uint8_t *cached = CachedAddr(expert + e.offset);
            e.time.start = stamp();
            data_cache_hit_invalidate((void *)cached, bytes);
#if defined(SDOV_RSP_LIVE) || defined(SDOV_RSP_CACHE)
            int winner = r->reduce(cached, rsp_blocks(finished), rsp_logits[finished]);
#else
            int winner = rsp_consume(cached, rsp_blocks(finished), rsp_logits[finished]);
#endif
            e.time.end = stamp();
            e.part = winner + 1;
            r->end = e.time.end;
#ifdef SDOV_RSP_LOOKAHEAD
            bool consumed = add_event(r, e) && winner >= 0;
            if (launched) {
                bool joined = join_expert_lookahead(&look);
                if (!add_event(r, look) || !joined)
                    return false;
                offset += look.n;
                ++part;
            }
            if (!consumed)
#else
            if (!add_event(r, e) || winner < 0)
#endif
                return false;
            if (observed < sent && !poll(r, &observed, sent))
                return false;
        }
#endif
    }
    return true;
}
#endif

static void report_events(const case_result *r, const char *name, unsigned bg)
{
    for (unsigned i = 0; i < r->used; ++i) {
        const event *e = &events[i];
        unsigned long lo = e->time.start, hi = e->time.end;
        switch (e->kind) {
        case PUB:
            debugf("SDOV,PUB,case=%s,bg=%u,first=%u,jobs=%u,lo=%lu,hi=%lu\n",
                   name, bg, e->first, e->n, lo, hi);
            break;
        case HEAD:
#ifdef SDOV_CONSUMER
            debugf("SDOV,HEAD,case=%s,bg=%u,first=%u,jobs=%u,lo=%lu,hi=%lu,head=%u,sent=%u,status=0x%08lx,ok=%d\n",
                   name, bg, e->first, e->n, lo, hi, e->offset, e->part,
                   (unsigned long)e->time.status, e->ok);
#elif defined(SDOV_DUO)
            debugf("SDOV,HEAD,case=%s,bg=%u,first=%u,jobs=%u,lo=%lu,hi=%lu,head=%u,sent=%u,status=0x%08lx,ok=1\n",
                   name, bg, e->first, e->n, lo, hi, e->offset, e->part,
                   (unsigned long)e->time.status);
#else
            debugf("SDOV,HEAD,case=%s,bg=%u,first=%u,jobs=%u,lo=%lu,hi=%lu,head=%u\n",
                   name, bg, e->first, e->n, lo, hi, e->offset);
#endif
            break;
#ifdef SDOV_RSP
        case RSP_CONSUME:
        {
#ifdef SDOV_DUO
            unsigned band = e->first % BANDS;
#else
            unsigned band = e->first;
#endif
            debugf("SDOV,RSP,case=%s,bg=%u,band=%u,role=%s,offset=0x%08x,bytes=%u,calls=%u,"
                   "lo=%lu,hi=%lu,winner=%d,bad=%u"
#ifdef SDOV_GATED
                   ",input=%s"
#endif
                   "\n", name, bg, e->first,
                   band < GATE_BANDS / 2 ? "gate" : band < GATE_BANDS ? "up" : "down",
                   e->offset, e->n, rsp_blocks(band), lo, hi, (int)e->part - 1,
                   rsp_bad[e->first]
#ifdef SDOV_GATED
#if defined(SDOV_ORDER) || defined(SDOV_GATED_LOOK)
                   , band >= GATE_BANDS ? "gated" : "base"
#else
                   , name[0] == 'g' && band >= GATE_BANDS ? "gated" : "base"
#endif
#endif
                   );
            break;
        }
#endif
#ifdef SDOV_GATED
        case GATE_PREP:
            debugf("SDOV,GATE,case=%s,expert=%u,after=%u,before=%u,lo=%lu,hi=%lu,"
                   "inputs=512,blocks=16,sp_bytes=1024,bad=%u\n",
                   name, e->first, e->offset, e->part, lo, hi, rsp_gate_bad[e->first]);
            break;
#endif
#ifdef SDOV_CONSUMER
#ifdef SDOV_JOIN
        case JOIN:
            debugf("SDOV,JOIN,case=%s,bg=%u,index=%u,band=%u,offset=0x%08x,bytes=%u,"
                   "lo=%lu,start=%lu,launched=%lu,wait=%lu,end=%lu,hi=%lu,status=0x%08lx,ok=%d\n",
                   name, bg, e->first, e->part, e->offset, e->n, (unsigned long)e->outer.start,
                   lo, (unsigned long)e->launched, (unsigned long)e->wait_start, hi,
                   (unsigned long)e->outer.end, (unsigned long)e->time.status, e->ok);
            break;
#endif
        case CONSUME:
            debugf("SDOV,CONSUME,case=%s,bg=%u,band=%u,offset=0x%08x,bytes=%u,lo=%lu,scan=%lu,hi=%lu,"
                   "sum=0x%08lx,expected=0x%08lx,ok=%d\n",
                   name, bg, e->first, e->offset, e->n, lo, (unsigned long)e->scan, hi,
                   (unsigned long)e->sum, (unsigned long)band_checksums[e->first],
                   e->sum == band_checksums[e->first]);
            break;
        case IDLE:
            debugf("SDOV,IDLE,case=%s,bg=%u,lo=%lu,hi=%lu\n", name, bg, lo, hi);
            break;
#endif
#ifdef SDOV_RSP_LOOKAHEAD
        case PI_LOOKAHEAD:
        {
            unsigned offset = e->offset;
#ifdef SDOV_CHAIN_ALL_HOT
            offset -= CART_SCRATCH;
#endif
            debugf("SDOV,PI,case=%s,bg=%u,kind=expert,index=%u,part=0,offset=0x%08x,bytes=%u,start=%lu,end=%lu\n",
                   name, bg, e->first, offset, e->n, lo, hi);
            debugf("SDOV,RSP_LOOK,case=%s,from=%u,to=%u,offset=0x%08x,bytes=%u,launch_lo=%lu,len=%lu,"
                   "launch_hi=%lu,join_lo=%lu,join_hi=%lu,status=0x%08lx,ok=%d\n",
                   name, e->first - 1, e->first, offset, e->n, (unsigned long)e->look_launch.start,
                   lo, (unsigned long)e->look_launch.end, (unsigned long)e->look_join.start,
                   (unsigned long)e->look_join.end, (unsigned long)e->look_status, e->look_ok);
            break;
        }
#endif
        default:
        {
            unsigned offset = e->offset;
#ifdef SDOV_CHAIN_ALL_HOT
            offset -= CART_SCRATCH;
#endif
#ifdef SDOV_CONSUMER
            debugf("SDOV,PI,case=%s,bg=%u,kind=%s,index=%u,part=%u,offset=0x%08x,bytes=%u,start=%lu,end=%lu,"
                   "lo=%lu,hi=%lu,status=0x%08lx,ok=%d\n",
                   name, bg, e->kind == PI_EXPERT ? "expert" : "background",
                   e->first, e->part, offset, e->n, lo, hi, (unsigned long)e->outer.start,
                   (unsigned long)e->outer.end, (unsigned long)e->time.status, e->ok);
#else
            debugf("SDOV,PI,case=%s,bg=%u,kind=%s,index=%u,part=%u,offset=0x%08x,bytes=%u,start=%lu,end=%lu\n",
                   name, bg, e->kind == PI_EXPERT ? "expert" : "background",
                   e->first, e->part, offset, e->n, lo, hi);
#endif
            break;
        }
        }
    }
}

#ifdef SDOV_DUO
#include "q8_sd_duo.inc"
#ifdef SDOV_PLACE
#include "q8_sd_place.inc"
#endif
#else
#ifdef SDOV_JOIN
static bool measure(const char *name, uint32_t lba, unsigned bg, bool overlap)
{
    const bool consume = true, full = false;
    case_result r = {.consume = true, .overlap = overlap};
#elif defined(SDOV_CONSUMER)
static bool measure(const char *name, uint32_t lba, unsigned bg, bool consume)
{
    case_result r = {.consume = consume};
    const bool full = false;
#elif defined(SDOV_RSP_LOOKAHEAD)
#ifdef SDOV_RSP_LIVE
static bool measure(const char *name, uint32_t lba, bool live, unsigned bg)
{
    case_result r = {.lookahead = true, .reduce = live ? rsp_consume_live : rsp_consume};
#elif defined(SDOV_RSP_CACHE)
static bool measure(const char *name, uint32_t lba, bool clear, unsigned bg)
{
    case_result r = {.lookahead = true, .reduce = clear ? rsp_consume_clear : rsp_consume_alias};
#elif defined(SDOV_RSP_RESIDENT)
static bool measure(const char *name, uint32_t lba, bool resident, unsigned bg)
{
    case_result r = {.lookahead = true};
#else
#ifdef SDOV_RETIRE
static bool measure(const char *name, uint32_t lba, bool lookahead, unsigned bg, bool record, bool dense)
#elif defined(SDOV_WATCH)
static bool measure(const char *name, uint32_t lba, bool lookahead, unsigned bg, bool record)
#else
static bool measure(const char *name, uint32_t lba, bool lookahead, unsigned bg)
#endif
{
    case_result r = {.lookahead = lookahead};
#ifdef SDOV_RETIRE
    r.dense_poll = dense;
#endif
#endif
    const bool full = false;
#else
static bool measure(const char *name, uint32_t lba, bool full, unsigned bg)
{
    case_result r = {0};
#endif
#if defined(SDOV_CADENCE) || defined(SDOV_EXTENT)
    set_guards(expert, SD_BYTES);
    set_guards(background, bg);
#endif
    /* A short or missing DMA must not inherit matching bytes from a prior case. */
    for (unsigned i = 0; i < SD_BYTES; ++i)
        expert[i] = oracle[i] ^ 0xff;
    for (unsigned offset = 0; offset < bg; offset += PI_LIMIT) {
        uint32_t seed = 0x9e3779b9u;
        for (unsigned i = 0; i < PI_LIMIT; ++i) {
            seed = next_payload(seed);
            background[offset + i] = (uint8_t)seed ^ 0xff;
        }
    }
    disable_interrupts();
#ifdef SDOV_RSP_RESIDENT
    uint32_t setup_start = stamp();
    rsp_select_kernel(resident);
    uint32_t load_done = stamp();
    uint32_t setup_end = load_done;
    if (resident) {
        rsp_resident_upload();
        setup_end = stamp();
    }
#endif
    uint32_t fast;
    fast_armed = true;
    bool armed = cart_write(FAST_CTL, 0x53430006u) &&
                 cart_read(FAST_CTL, &fast) && (fast >> 16) == 0x5b06;
#ifdef SDOV_WATCH
    /* Keep CPU launch phase and MMIO markers identical with the recorder off.
     * No profiling reads, USB or trace fetches inside the measured region. */
    engine_run watch = {0};
    bool ok = armed && open_empty_list() && engine_start(&watch, record) &&
              run_case(&r, lba, full, bg);
    watch.vi_out = engine_vi();
#ifdef SDOV_SCAN
    watch.polls = r.polls;
#endif
#else
    bool ok = armed && open_empty_list() && run_case(&r, lba, full, bg);
#endif
#ifdef SDOV_RSP
    if (!ok)
        r.end = stamp();
#else
    r.end = stamp();
#endif
#ifdef SDOV_WATCH
    bool cleanup_failed = !engine_finish(&watch, record, ok && engine_mark(&watch.mark[1], CLOSE_TAG));
#else
    bool cleanup_failed = !stop_and_disarm();
    if (cleanup_failed)
        recovery_disarm();
#endif
    enable_interrupts();

    unsigned sd_bad = 0, pi_bad = 0;
    if (ok) {
        for (unsigned i = 0; i < SD_BYTES; ++i)
            sd_bad += oracle[i] != expert[i];
        for (unsigned i = 0; i < bg; i += PI_LIMIT)
            pi_bad += background_bad(background + i);
#if defined(SDOV_CADENCE) || defined(SDOV_EXTENT)
        sd_bad += guard_errors(expert, SD_BYTES);
        pi_bad += guard_errors(background, bg);
#endif
    }
    bool disarmed = !list_active && !fast_armed && !timing_tuned;
    unsigned errors = !ok + cleanup_failed + (sd_bad != 0) + (pi_bad != 0);
#ifdef SDOV_RSP
    unsigned rsp_errors = 0, consumed = 0;
    memset(rsp_bad, 0, sizeof(rsp_bad));
    for (unsigned i = 0; i < r.used; ++i) {
        const event *e = &events[i];
        if (e->kind != RSP_CONSUME)
            continue;
        ++consumed;
        rsp_bad[e->first] = e->part
            ? rsp_compare(oracle + e->offset, rsp_blocks(e->first), rsp_logits[e->first], e->part - 1, false)
            : 1;
        rsp_errors += rsp_bad[e->first];
    }
    rsp_errors += BANDS - consumed;
    errors += rsp_errors != 0;
#endif
#ifdef SDOV_CONSUMER
    unsigned checksum_bad = 0, consumed = 0;
    for (unsigned i = 0; i < r.used; ++i) {
        const event *e = &events[i];
        if (e->kind == CONSUME) {
            ++consumed;
            checksum_bad += e->sum != band_checksums[e->first];
        }
    }
    checksum_bad += consumed != (consume ? BANDS : 0);
    errors += checksum_bad != 0;
#ifdef SDOV_JOIN
    debugf("SDOV,JOIN_ARM,case=%s,bg=%u,overlap=%d\n", name, bg, overlap);
#else
    debugf("SDOV,CONSUMER_ARM,case=%s,bg=%u,enabled=%d\n", name, bg, consume);
#endif
#endif
#ifdef SDOV_RSP_LIVE
    debugf("SDOV,RSP_REDUCER,case=%s,id=%s\n", name, live ? "live" : "base");
#elif defined(SDOV_RSP_CACHE)
    debugf("SDOV,RSP_CACHE,case=%s,id=%s,entry=0x%08lx\n",
           name, clear ? "clear" : "alias", (unsigned long)(uintptr_t)r.reduce);
#elif defined(SDOV_RSP_RESIDENT)
    debugf("SDOV,RSP_RESIDENT,case=%s,id=%s,setup_start=%lu,load_done=%lu,setup_end=%lu,activation_bytes=%u\n",
           name, resident ? "resident" : "base", (unsigned long)setup_start,
           (unsigned long)load_done, (unsigned long)setup_end,
           resident ? (unsigned)sizeof(rsp_activation) : 0u);
#endif
    debugf("SDOV,CASE,case=%s,bg=%u,lba=%lu,start=%lu\n",
           name, bg, (unsigned long)lba, (unsigned long)r.start);
    report_events(&r, name, bg);
#ifdef SDOV_CONSUMER
    debugf("SDOV,CASE_END,case=%s,bg=%u,end=%lu,issue=%lu,observe=%lu,total=%lu,polls=%u,"
           "sd_bad=%u,pi_bad=%u,disarmed=%d,overflow=%d,errors=%u,checksum_bad=%u,empty=%u,"
           "empty_omitted=%u,empty_omitted_count=%lu\n",
           name, bg, (unsigned long)r.end, (unsigned long)r.issue, (unsigned long)r.observe,
           (unsigned long)(r.end - r.start), r.polls, sd_bad, pi_bad, disarmed, r.overflow, errors,
           checksum_bad, r.empty, r.empty_omitted, (unsigned long)r.empty_omitted_count);
#elif defined(SDOV_RSP)
    debugf("SDOV,CASE_END,case=%s,bg=%u,end=%lu,issue=%lu,observe=%lu,total=%lu,polls=%u,"
           "sd_bad=%u,pi_bad=%u,disarmed=%d,overflow=%d,errors=%u,rsp_bad=%u\n",
           name, bg, (unsigned long)r.end, (unsigned long)r.issue, (unsigned long)r.observe,
           (unsigned long)(r.end - r.start), r.polls, sd_bad, pi_bad, disarmed, r.overflow,
           errors, rsp_errors);
#ifdef SDOV_WATCH
#ifdef SDOV_RETIRE
    debugf("SDOV,RETIRE,case=%s,dense=%d,entered=%d,begin=%lu,end=%lu,index=%u,reads=%u,"
           "before=%u,after=%u,pi=0x%08lx\n", name, r.dense_poll, r.probed,
           (unsigned long)r.probe_begin, (unsigned long)r.probe_end, r.first_poll,
           r.extra_polls, r.before_head, r.after_head, (unsigned long)r.pi_state);
#endif
    debugf("SDOV,WATCH,case=%s,on=%d,vi_in=%u,vi_out=%u,start=%lu,reg=0x%04x,stable=%d,clear=%d\n",
           name, record, watch.vi_in, watch.vi_out, (unsigned long)r.start,
           watch.reg, watch.stable, !cleanup_failed);
    if (!cleanup_failed)
        engine_dump(name, &watch, record);
#endif
#else
    debugf("SDOV,CASE_END,case=%s,bg=%u,end=%lu,issue=%lu,observe=%lu,total=%lu,polls=%u,"
           "sd_bad=%u,pi_bad=%u,disarmed=%d,overflow=%d,errors=%u\n",
           name, bg, (unsigned long)r.end, (unsigned long)r.issue, (unsigned long)r.observe,
           (unsigned long)(r.end - r.start), r.polls, sd_bad, pi_bad, disarmed, r.overflow, errors);
#endif
    return errors == 0;
}
#endif

#endif

static const char *probe_cart(bool *usb_safe)
{
    uint32_t fast, status;
    if (!sc64aux_ready())
        return "sc64_signature";
    if (!cart_read(FAST_CTL, &fast)) {
        *usb_safe = false;
        return "sc64_signature";
    }
    if ((fast >> 16) != 0x5b00) {
        *usb_safe = (fast >> 19) != 0x0b60;
        return "sc64_signature";
    }
    if (!cart_read(SL_CTL, &status) || (status & (LIST_ON | LIST_BUSY))) {
        *usb_safe = false;
        return "list_not_idle";
    }
#if defined(SDOV_ENGINE) || defined(SDOV_WATCH)
    if (!cart_read(ENGINE_TRACE, &status) || status >> 16 != 0x0800)
        return "recorder_not_idle";
#endif
    bool present = open_empty_list();
    recovery_disarm();
    return present ? NULL : "list_unsupported";
}

int main(void)
{
    t64_crash_recovery_install();
#ifdef SDOV_ORDER
    t64_status_init("q8_sd_gated_order", T64_BUILD_SHA);
#elif defined(SDOV_CHAIN_LENGTH)
    t64_status_init("q8_sd_chain_length", T64_BUILD_SHA);
#elif defined(SDOV_CHAIN_ALL_HOT)
    t64_status_init("q8_sd_chain_all_hot", T64_BUILD_SHA);
#elif defined(SDOV_CHAIN_RESIDENT) && defined(SDOV_CHAIN_WATCH)
    t64_status_init("q8_sd_chain_resident_watch", T64_BUILD_SHA);
#elif defined(SDOV_CHAIN_RESIDENT)
    t64_status_init("q8_sd_chain_resident", T64_BUILD_SHA);
#elif defined(SDOV_CHAIN_BALANCE)
    t64_status_init("q8_sd_chain_balance", T64_BUILD_SHA);
#elif defined(SDOV_CHAIN_DISTINCT)
    t64_status_init("q8_sd_chain_distinct", T64_BUILD_SHA);
#elif defined(SDOV_CHAIN_PHASE)
    t64_status_init("q8_sd_chain_phase", T64_BUILD_SHA);
#elif defined(SDOV_CHAIN_PARTITION)
    t64_status_init("q8_sd_chain_partition", T64_BUILD_SHA);
#elif defined(SDOV_CHAIN_TILE) && defined(SDOV_CHAIN_WATCH)
    t64_status_init("q8_sd_chain_tile_watch", T64_BUILD_SHA);
#elif defined(SDOV_CHAIN_PROBE)
    t64_status_init("q8_sd_chain_probe", T64_BUILD_SHA);
#elif defined(SDOV_CHAIN_HOT)
    t64_status_init("q8_sd_chain_hot", T64_BUILD_SHA);
#elif defined(SDOV_CHAIN_TILE)
    t64_status_init("q8_sd_chain_tile", T64_BUILD_SHA);
#elif defined(SDOV_CHAIN)
    t64_status_init("q8_sd_chain", T64_BUILD_SHA);
#elif defined(SDOV_MID)
    t64_status_init("q8_sd_mid", T64_BUILD_SHA);
#elif defined(SDOV_BRIDGE)
    t64_status_init("q8_sd_bridge", T64_BUILD_SHA);
#elif defined(SDOV_TAIL_RELEASE)
    t64_status_init("q8_sd_tail_release", T64_BUILD_SHA);
#elif defined(SDOV_GATED_LOOK) && defined(SDOV_WATCH)
    t64_status_init("q8_sd_gated_look_watch", T64_BUILD_SHA);
#elif defined(SDOV_GATED_LOOK)
    t64_status_init("q8_sd_gated_look", T64_BUILD_SHA);
#elif defined(SDOV_FACTOR)
    t64_status_init("q8_sd_gated_factor", T64_BUILD_SHA);
#elif defined(SDOV_CROSS)
    t64_status_init("q8_sd_gated_cross", T64_BUILD_SHA);
#elif defined(SDOV_PLACE)
    t64_status_init("q8_sd_gated_place", T64_BUILD_SHA);
#elif defined(SDOV_GATED) && defined(SDOV_WATCH)
    t64_status_init("q8_sd_gated_watch", T64_BUILD_SHA);
#elif defined(SDOV_GATED)
    t64_status_init("q8_sd_gated", T64_BUILD_SHA);
#elif defined(SDOV_SLICE)
    t64_status_init("q8_sd_slice", T64_BUILD_SHA);
#elif defined(SDOV_DUO)
    t64_status_init("q8_sd_duo", T64_BUILD_SHA);
#elif defined(SDOV_RETIRE)
    t64_status_init("q8_sd_retire", T64_BUILD_SHA);
#elif defined(SDOV_SCAN)
    t64_status_init("q8_sd_scan", T64_BUILD_SHA);
#elif defined(SDOV_WATCH)
    t64_status_init("q8_sd_watch", T64_BUILD_SHA);
#elif defined(SDOV_RSP_LIVE)
    t64_status_init("q8_sd_rsp_live", T64_BUILD_SHA);
#elif defined(SDOV_RSP_CACHE)
    t64_status_init("q8_sd_rsp_cache", T64_BUILD_SHA);
#elif defined(SDOV_RSP_RESIDENT)
    t64_status_init("q8_sd_rsp_resident", T64_BUILD_SHA);
#elif defined(SDOV_RSP_LOOKAHEAD)
    t64_status_init("q8_sd_rsp_look", T64_BUILD_SHA);
#elif defined(SDOV_RSP)
    t64_status_init("q8_sd_rsp", T64_BUILD_SHA);
#elif defined(SDOV_PHASE_SPLIT)
    t64_status_init("q8_sd_phase_split", T64_BUILD_SHA);
#elif defined(SDOV_PHASE_CROSS)
    t64_status_init("q8_sd_phase_cross", T64_BUILD_SHA);
#elif defined(SDOV_PHASE_HOLDOUT)
    t64_status_init("q8_sd_phase_holdout", T64_BUILD_SHA);
#elif defined(SDOV_PHASE)
    t64_status_init("q8_sd_phase", T64_BUILD_SHA);
#elif defined(SDOV_RESTART)
    t64_status_init("q8_sd_restart", T64_BUILD_SHA);
#elif defined(SDOV_WINDOW)
    t64_status_init("q8_sd_window", T64_BUILD_SHA);
#elif defined(SDOV_EXTENT)
    t64_status_init("q8_sd_extent", T64_BUILD_SHA);
#else
    t64_status_init("q8_sd_overlap", T64_BUILD_SHA);
#endif
    debug_init_emulog();
    for (unsigned i = 0; i < 4; ++i)
        boot_timing[i] = PI_REG(0x14 + 4 * i);

    t64_crash_recovery_set_pre_crash_hook(recovery_disarm);
    sc64aux_set_reboot_hook(recovery_disarm);
    bool usb_safe = true;
    disable_interrupts();
    const char *reason = probe_cart(&usb_safe);
    enable_interrupts();
    if (usb_safe)
        debug_init_usblog();
    debugf("SDOV,BOOT,scratch=0x02000000,sd_bytes=1253376,rom_offset=0x00060000,vi=320x128x16\n");
#ifdef SDOV_PHASE_SPLIT
    debugf("SDOV,PHASE_SPLIT_PLAN,windows=4896/7344,k=144/160,cut=0/96/112/128/128/112/96/0,"
           "groups=8,group_sectors=256,tail=400-k,jobs=10/18,poll_us=50,control=0x09,"
           "vi_target=178,cases=32\n");
#elif defined(SDOV_PHASE_CROSS)
    debugf("SDOV,PHASE_CROSS_PLAN,windows=4896/7344,k=144/204,d=144/204,center=8x256,"
           "tail=400-k,sectors=2448,jobs=10,poll_us=50,control=0x09,vi_target=178,"
           "order=144:144/204:144/204:204/144:204/reverse,origin=0x%08x,min=0x%08x,end=0x%08x,cases=16\n",
           PHASE_CROSS_ORIGIN, PHASE_CROSS_MIN, PHASE_CROSS_END);
#elif defined(SDOV_PHASE_HOLDOUT)
    debugf("SDOV,PHASE_HOLDOUT_PLAN,windows=4896/7344/9792/12240/14688/17136,k=144/160/160/144,"
           "center=8x256,tail=400-k,sectors=2448,jobs=10,poll_us=50,control=0x09,"
           "vi_target=178,controls=a/b,cases=24\n");
#elif defined(SDOV_PHASE)
    debugf("SDOV,PHASE_PLAN,windows=4896/7344,k=144/145/146/148/152/160/176/204,"
           "center=8x256,tail=400-k,sectors=2448,jobs=10,poll_us=50,control=0x09,"
           "vi_target=178,order=forward/reverse,cases=32\n");
#elif defined(SDOV_RESTART)
    debugf("SDOV,RESTART_PLAN,windows=4896/7344,prefix=102,center=2048,units=256/128/64,"
           "tail=230/68,sectors=2448,poll_us=50,control=0x09,vi_target=178,"
           "order=256/128/64/64/128/256\n");
#elif defined(SDOV_PACE)
    debugf("SDOV,PACE_PLAN,jobs=8,sectors=16,control=0x09,vi_target=178,poll_us=4,gaps=queued/0/20/80\n");
#elif defined(SDOV_STREAM)
    debugf("SDOV,STREAM_PLAN,jobs=8,sectors=16,control=0x09,vi_target=178,polls=4/50,gap_us=50\n");
#elif defined(SDOV_ENGINE)
    debugf("SDOV,ENGINE_PLAN,paths=list16/stock16/list1,control=0x09,vi_target=178,poll_us=4\n");
#elif defined(SDOV_JOIN)
    debugf("SDOV,JOIN_PLAN,background=2097152,burst=32768,guard=16,empty_limit=%u\n", EMPTY_LIMIT);
#elif defined(SDOV_VOLUME)
    debugf("SDOV,VOLUME_PLAN,background=0/1048576/1572864,burst=32768,guard=16,empty_limit=%u\n", EMPTY_LIMIT);
#elif defined(SDOV_CONSUMER)
    debugf("SDOV,CONSUMER_PLAN,background=2097152,bursts=16384/32768,guard=16,empty_limit=%u\n", EMPTY_LIMIT);
#elif defined(SDOV_EXTENT)
    debugf("SDOV,EXTENT_PLAN,sectors=16/102/68/204,guard=16,poll_us=50\n");
#ifdef SDOV_WINDOW
#ifdef SDOV_GATED_LOOK
#ifdef SDOV_CHAIN_DISTINCT
    debugf("SDOV,WINDOW,offset=%u,sectors=%u\n", duo_window[0] / SECTOR_BYTES, EXTENT_SECTORS);
#else
    debugf("SDOV,WINDOW,offset=4896,sectors=2448\n");
#endif
#else
    debugf("SDOV,WINDOW,offset=2448,sectors=2448\n");
#endif
#endif
#ifdef SDOV_RSP
#ifdef SDOV_PLACE
    debugf("SDOV,PLACE_PLAN,arms="
#ifdef SDOV_FACTOR
           "aa0/ab1/bb2/ba3/ba4/bb5/ab6/aa7"
#elif defined(SDOV_CROSS)
           "original0/cross1/cross2/original3"
#else
           "normal0/swap1/swap2/normal3"
#endif
           ",a_offset=2448,b_offset=4896,"
           "bands=12,calls_per_band=16,pi=idle,clear=0x%08lx\n",
           (unsigned long)(uintptr_t)rsp_consume_clear);
#ifdef SDOV_FACTOR
    debugf("SDOV,FACTOR_PLAN,codes=first,scales=second,weights=both,classes=post_sweep\n");
#elif defined(SDOV_CROSS)
    debugf("SDOV,CROSS_PLAN,weights=ordinal,slots=ordinal,input=original/cross,classes=post_sweep\n");
#endif
#elif defined(SDOV_CHAIN)
    debugf("SDOV,CHAIN_PLAN,arms="
#ifdef SDOV_CHAIN_WATCH
           CHAIN_WATCH_ARMS
#else
           CHAIN_ARMS
#endif
#ifdef SDOV_CHAIN_HOT
           ",windows=7344/4896/7344/4896,jobs=33"
#elif defined(SDOV_CHAIN_ALL_HOT)
           ",windows=4896/7344/4896/7344,jobs=0"
#elif defined(SDOV_CHAIN_RESIDENT)
           ",windows=4896/7344/4896/7344,jobs=40"
#elif defined(SDOV_CHAIN_DISTINCT)
           ",windows=9792/12240/14688/17136,jobs=40"
#elif defined(SDOV_CHAIN_PHASE)
           ",windows=4896/7344/4896/7344,jobs=40/40/40/40"
#elif defined(SDOV_CHAIN_PARTITION)
           ",windows=4896/7344/4896/7344,jobs=44/40/40"
#else
           ",windows=4896/7344/4896/7344,jobs=44"
#endif
#ifdef SDOV_CHAIN_ALL_HOT
           ",bands=112,pi=148,calls=2304,head=0,prefix_jobs=0,prefix_sectors=0,"
           "tail_jobs=0,poll_us=0,recorder=off"
#elif defined(SDOV_CHAIN_RESIDENT)
           ",bands=112,pi=148,calls=2304,head=8,prefix_jobs=6,prefix_sectors=1424,"
           "tail_jobs=4,poll_us=50,recorder="
#ifdef SDOV_CHAIN_WATCH
           "0101/1010"
#else
           "off"
#endif
#elif defined(SDOV_CHAIN_BALANCE)
           ",bands=112,pi=148,calls=2304,head=9/8/8,prefix_jobs=6,prefix_sectors=1382/1424/1440,"
           "tail_jobs=5/4/4,poll_us=50,recorder=off"
#elif defined(SDOV_CHAIN_DISTINCT)
           ",bands=112,pi=148,calls=2304,head=8,prefix_jobs=6,prefix_sectors=1424/1440,"
           "tail_jobs=4,poll_us=50,recorder=1111"
#elif defined(SDOV_CHAIN_PHASE)
           ",bands=112,pi=148,calls=2304,head=8/8/8/8,prefix_jobs=6,prefix_sectors=1424/1440/1456/1484,"
           "tail_jobs=4/4/4/4,poll_us=50,recorder=11111111"
#elif defined(SDOV_CHAIN_PARTITION)
           ",bands=112,pi=148,calls=2304,head=9/8/8,prefix_jobs=6,prefix_sectors=1382/1424/1479,"
           "tail_jobs=5/4/4,poll_us=50,recorder=111111"
#else
           ",bands=112,pi=148,calls=2304,head=9,prefix_jobs=6,prefix_sectors=1382,"
           "tail_jobs=5,poll_us=50,recorder="
#ifdef SDOV_CHAIN_WATCH
           "0101/1010"
#else
           "off"
#endif
#endif
           ",clear=0x%08lx\n", (unsigned long)(uintptr_t)rsp_consume_clear);
#if defined(SDOV_CHAIN_WATCH) && !defined(SDOV_CHAIN_TILE)
    debugf("SDOV,CHAIN_WATCH_PLAN,band=%u,control=0x0b,record=0101/1010\n", CHAIN_WATCH_BAND);
#endif
#ifdef SDOV_CHAIN_SLOTS
    debugf("SDOV,CHAIN_SLOTS_PLAN,full=4x1253376,slots=2x52224,guard=16,parity=global,chain=always\n");
#endif
#ifdef SDOV_CHAIN_LENGTH
    debugf("SDOV,CHAIN_LENGTH_PLAN,order=1/2/3/4/4/3/2/1,mode=slots\n");
#endif
#ifdef SDOV_CHAIN_TILE
    debugf("SDOV,CHAIN_TILE_PLAN,inputs=512/2048,output=256,dmem=0/512/2560,"
#ifdef SDOV_CHAIN_PROBE
           "scratch=1,fill=band,drain=band,order=tile/tile/tile/tile/tile/tile\n");
    debugf("SDOV,CHAIN_PROBE_PLAN,one=%u/%u/%u,gate_tile=%u,down_tile=%u\n",
           CHAIN_PROBE_ONE_FROM, CHAIN_PROBE_ONE_FROM + 1, CHAIN_PROBE_ONE_HEAD,
           CHAIN_PROBE_GATE_TILE, CHAIN_PROBE_DOWN_TILE);
#elif defined(SDOV_CHAIN_HOT)
           "scratch=1,fill=band,drain=band,order=tile/tile/tile/tile\n");
    debugf("SDOV,CHAIN_HOT_PLAN,order=b/a/b/a,hot_cart=0x%08x,cold_cart=0x%08x,serial_band=28,early_band=0\n",
           CHAIN_HOT_CART, CART_SCRATCH);
#elif defined(SDOV_CHAIN_RESIDENT)
           "scratch=1,fill=band,drain=band,order=all-tile\n");
    debugf("SDOV,CHAIN_RESIDENT_PLAN,arms=" CHAIN_ARMS
           ",preload_base=1536,preload_down=1024,dmem=0/1536/3584,pc=0/8/16,preloads=4/4\n");
#ifdef SDOV_CHAIN_ALL_HOT
    debugf("SDOV,CHAIN_ALL_HOT_PLAN,cart=0x%08x/0x%08x/0x%08x/0x%08x,load=once,guard=%u,mode=6\n",
           chain_all_hot_cart(0), chain_all_hot_cart(1), chain_all_hot_cart(2),
           chain_all_hot_cart(3), CHAIN_HOT_GUARD);
#endif
#elif defined(SDOV_CHAIN_BALANCE)
           "scratch=1,fill=band,drain=band,order=all-tile\n");
    debugf("SDOV,CHAIN_BALANCE_PLAN,blocks=HCSSCH/CSHHSC/SHCCHS,kinds=hybrid/k144/k160,cases=18\n");
#elif defined(SDOV_CHAIN_DISTINCT)
           "scratch=1,fill=band,drain=band,order=all-tile\n");
#elif defined(SDOV_CHAIN_PHASE)
           "scratch=1,fill=band,drain=band,order=tile/tile/tile/tile/tile/tile/tile/tile\n");
#elif defined(SDOV_CHAIN_PARTITION)
           "scratch=1,fill=band,drain=band,order=tile/tile/tile/tile/tile/tile\n");
#else
           "scratch=1,fill=band,drain=band,order=serial/tile/tile/serial\n");
#endif
#ifdef SDOV_CHAIN_WATCH
#ifdef SDOV_CHAIN_DISTINCT
    debugf("SDOV,CHAIN_WATCH_PLAN,band=0,control=0x0b,record=1111\n");
    debugf("SDOV,CHAIN_DISTINCT_PLAN,sources=c/d/e/f,windows=9792/12240/14688/17136,"
           "k=144/160/160/144,center=8x256,tail=400-k,jobs=10,slice=6/4\n");
#elif defined(SDOV_CHAIN_PHASE)
    debugf("SDOV,CHAIN_WATCH_PLAN,band=0,control=0x0b,record=11111111\n");
    debugf("SDOV,CHAIN_PHASE_PLAN,k=144/160/176/204,center=8x256,tail=400-k,jobs=10\n");
#elif defined(SDOV_CHAIN_RESIDENT)
    debugf("SDOV,CHAIN_WATCH_PLAN,band=0,control=0x0b,record=0101/1010\n");
#elif defined(SDOV_CHAIN_PARTITION)
    debugf("SDOV,CHAIN_WATCH_PLAN,band=0,control=0x0b,record=111111\n");
    debugf("SDOV,CHAIN_PARTITION_PLAN,variants=hybrid/compact/aligned,parts=102+8x256+230+68/144+9x256/204+8x255+204\n");
#else
    debugf("SDOV,CHAIN_WATCH_PLAN,band=%u,control=0x0b,record=0101/1010\n", CHAIN_WATCH_BAND);
#endif
#endif
#endif
#elif defined(SDOV_DUO)
    debugf("SDOV,DUO_PLAN,arms="
#ifdef SDOV_ORDER
           "forward0/reverse1/reverse2/forward3"
#elif defined(SDOV_BRIDGE)
           BRIDGE_ARMS
#elif defined(SDOV_TAIL_RELEASE)
           TAIL_RELEASE_ARMS
#elif defined(SDOV_GATED_LOOK) && defined(SDOV_WATCH)
           GATED_LOOK_WATCH_ARMS
#elif defined(SDOV_GATED_LOOK)
           "serial0/look1/look2/serial3"
#elif defined(SDOV_GATED) && defined(SDOV_WATCH)
           "base0/gated1/gated2/base3/base4/gated5/gated6/base7"
#elif defined(SDOV_GATED)
           "base0/gated1/gated2/base3"
#elif defined(SDOV_SLICE)
           "dual0/single1/single2/dual3"
#else
           "drain0/head1/early2/early3/head4/drain5"
#endif
           ",extent=hybrid,"
           "rows=64,bands=56,pi=74,jobs=22,calls=1152,release=band,depth=1,chunk=file_first,"
           "poll_us=50,head=all,recorder="
#if defined(SDOV_TAIL_RELEASE) || defined(SDOV_BRIDGE)
           "on"
#elif defined(SDOV_WATCH)
           "paired"
#else
           "off"
#endif
           ",clear=0x%08lx\n",
           (unsigned long)(uintptr_t)rsp_consume_clear);
#ifdef SDOV_SLICE
    debugf("SDOV,SLICE_PLAN,arms="
#ifdef SDOV_ORDER
           "forward0/reverse1/reverse2/forward3"
#elif defined(SDOV_BRIDGE)
           BRIDGE_ARMS
#elif defined(SDOV_TAIL_RELEASE)
           TAIL_RELEASE_ARMS
#elif defined(SDOV_GATED_LOOK) && defined(SDOV_WATCH)
           GATED_LOOK_WATCH_ARMS
#elif defined(SDOV_GATED_LOOK)
           "serial0/look1/look2/serial3"
#elif defined(SDOV_GATED) && defined(SDOV_WATCH)
           "base0/gated1/gated2/base3/base4/gated5/gated6/base7"
#elif defined(SDOV_GATED)
           "base0/gated1/gated2/base3"
#else
           "dual0/single1/single2/dual3"
#endif
           ",head=9,prefix_jobs=6,prefix_sectors=1382,tail_jobs=5\n");
#endif
#ifdef SDOV_GATED
#ifdef SDOV_GATED_LOOK
    debugf("SDOV,GATED_PLAN,policy=single,b_offset=7344,gate_inputs=512,down_blocks=16,"
           "sp_bytes=1024,scales=fp32,after=postjoin_head,weights=file_bytes\n");
    debugf("SDOV,GATED_LOOK_PLAN,a_offset=4896,b_offset=7344,gated=all,cross_bundle="
#ifdef SDOV_BRIDGE
           "bridge\n"
#else
           "0\n"
#endif
    );
#else
    debugf("SDOV,GATED_PLAN,policy=single,b_offset=4896,gate_inputs=512,down_blocks=16,"
           "sp_bytes=1024,scales=fp32,after=postjoin_head,weights=synthetic\n");
#endif
#ifdef SDOV_ORDER
    debugf("SDOV,ORDER_PLAN,arms=forward0/reverse1/reverse2/forward3,a_offset=2448,b_offset=4896,"
           "gated=all,slots=ordinal,oracle=source\n");
#endif
#ifdef SDOV_BRIDGE
    debugf("SDOV,GATED_WATCH_PLAN,control=0x09,vi_target=178,record=1111\n");
#ifdef SDOV_MID
    debugf("SDOV,BRIDGE_PLAN,from_band=27,to_band=28,head=12,bytes=52224,enabled=1111\n");
    debugf("SDOV,MID_PLAN,from_band=33,to_band=34,tile=6,tiles=24,head=15,enabled=0110\n");
#else
    debugf("SDOV,BRIDGE_PLAN,from_band=27,to_band=28,head=12,bytes=52224,enabled=0110\n");
#endif
#elif defined(SDOV_TAIL_RELEASE)
    debugf("SDOV,GATED_WATCH_PLAN,control=0x09,vi_target=178,record=111111\n");
    debugf("SDOV,TAIL_RELEASE_PLAN,min_count=0/3750000/4218750/4218750/3750000/0,idle_us=50\n");
#elif defined(SDOV_WATCH)
    debugf("SDOV,GATED_WATCH_PLAN,control=0x09,vi_target=178,record=0101/1010\n");
#endif
#endif
#else
    debugf("SDOV,RSP_PLAN,extent=hybrid,background=0,rows=64,bands=28,gate=8,up=8,down=12,"
           "gate_up_calls=24,down_calls=16,pi_chunks=37,mode=polling\n");
#endif
#endif
#ifdef SDOV_RSP_LIVE
    debugf("SDOV,RSP_LOOK_PLAN,arms=base0/live1/live2/base3,release=band,depth=1,chunk=file_first\n");
    debugf("SDOV,RSP_REDUCER_PLAN,base=stack_be_bytes,live=register_be_lhu,lookahead=all\n");
#elif defined(SDOV_RSP_CACHE) && !defined(SDOV_DUO)
    debugf("SDOV,RSP_LOOK_PLAN,arms=alias0/clear1/clear2/alias3,release=band,depth=1,chunk=file_first\n");
    debugf("SDOV,RSP_CACHE_PLAN,alias=0x%08lx,clear=0x%08lx,stack=0x%08lx,"
           "load=0x%08lx,read=0x%08lx,launch=0x%08lx,wait=0x%08lx\n",
           (unsigned long)(uintptr_t)rsp_consume_alias, (unsigned long)(uintptr_t)rsp_consume_clear,
           (unsigned long)(uintptr_t)rsp_consume, (unsigned long)(uintptr_t)rsp_load_data,
           (unsigned long)(uintptr_t)rsp_read_data, (unsigned long)(uintptr_t)__rsp_run_async,
           (unsigned long)(uintptr_t)rsp_wait);
#elif defined(SDOV_RSP_RESIDENT)
    debugf("SDOV,RSP_LOOK_PLAN,arms=base0/resident1/resident2/base3,release=band,depth=1,chunk=file_first\n");
    debugf("SDOV,RSP_RESIDENT_PLAN,reduce=stack,activation=0/512/1024,codes=1536,sums=3584,bytes=1536\n");
#elif defined(SDOV_RSP_LOOKAHEAD) && !defined(SDOV_DUO)
    debugf("SDOV,RSP_LOOK_PLAN,arms=serial0/look1/look2/serial3,release=band,depth=1,chunk=file_first\n");
#endif
#if defined(SDOV_WATCH) && !defined(SDOV_DUO)
    debugf("SDOV,WATCH_PLAN,control=0x09,vi_target=178,record=0101/1010\n");
#ifdef SDOV_RETIRE
    debugf("SDOV,SCAN_PLAN,head=all,capacity=%u,added_reads=window\n", ENGINE_POLLS);
    debugf("SDOV,RETIRE_PLAN,quiet=%u,single=%u,dense=%u,stop=%u,blocks=2\n",
           QUIET_AT, SINGLE_AT, DENSE_AT, STOP_AT);
#elif defined(SDOV_SCAN)
    debugf("SDOV,SCAN_PLAN,head=all,capacity=%u,added_reads=0\n", ENGINE_POLLS);
#endif
#endif
#elif defined(SDOV_CADENCE)
    debugf("SDOV,CADENCE_PLAN,background=2097152,bursts=16384/32768/65536,guard=16\n");
#endif

    bool mounted = false;
    bool release_card = false;
#if !defined(SDOV_DUO) && !defined(SDOV_RESTART)
    uint32_t lba = 0;
#endif
    if (!reason && get_memory_size() < 8 * 1024 * 1024)
        reason = "expansion_pak";
    if (!reason) {
#ifdef SDOV_DUO
        if (!duo_allocate())
#else
        oracle = malloc_uncached_aligned(16, SD_BYTES);
#if defined(SDOV_CADENCE) || defined(SDOV_EXTENT)
        expert = malloc_uncached_aligned(4096, SD_BYTES + 4096 + 16);
#ifdef SDOV_EXTENT
        background = malloc_uncached_aligned(4096, 4096 + 16);
#else
        background = malloc_uncached_aligned(4096, BACKGROUND_BYTES + 4096 + 16);
#endif
        if (expert) expert += 4096;
        if (background) background += 4096;
#else
        expert = malloc_uncached_aligned(4096, SD_BYTES);
        background = malloc_uncached_aligned(4096, BACKGROUND_BYTES);
#endif
        if (!oracle || !expert || !background)
#endif
            reason = "rdram_allocation";
    }
    if (!reason) {
        uint32_t flags;
        if (!firmware_sd_op(2, &flags)) {
            reason = "sd_status";
        } else {
            release_card = !(flags & 2);
            mounted = debug_init_sdfs("sd:/", -1);
            if (!mounted)
                reason = "sd_mount";
            else if (!firmware_sd_op(2, &flags) || (flags & 7) != 7)
                reason = "sd_block_address";
#ifdef SDOV_DUO
            else
                reason = duo_prepare();
#elif defined(SDOV_PHASE_HOLDOUT)
            else
                reason = restart_preflight();
#elif !defined(SDOV_RESTART)
            else
                reason = prepare_oracle(&lba
#ifdef SDOV_WINDOW
                                        , WINDOW_BYTES
#endif
                                        );
#endif
        }
    }

    unsigned cases = 0, errors = 0;
    if (reason) {
        debugf("SDOV,UNSUPPORTED,reason=%s\n", reason);
#ifdef SDOV_RSP
        /* No card or register prerequisites for this resident arithmetic smoke. */
        if (usb_safe && !fast_armed && !list_active
#ifdef SDOV_SLICE
            && strcmp(reason, "identical_descriptor") != 0
#endif
#ifdef SDOV_GATED
            && strcmp(reason, "gated_window_unavailable") != 0
#endif
            ) {
            prepare_rsp_consumer();
#ifdef SDOV_RSP_RESIDENT
            errors = rsp_resident_suite();
#elif defined(SDOV_RSP_CACHE)
            errors = rsp_cache_suite();
#else
            errors = rsp_smoke();
#endif
#ifdef SDOV_CHAIN_TILE
            errors += rsp_chain_tile_smoke();
#elif defined(SDOV_GATED)
            errors += rsp_gated_smoke();
#ifdef SDOV_MID
            errors += mid_smoke();
#endif
#endif
            debugf("SDOV,RSP_SMOKE,bands=28,logits=1792,errors=%u\n", errors);
#ifdef SDOV_PLACE
            if (!errors && !strcmp(reason, "sc64_signature"))
                errors += duo_place_smoke();
#endif
        }
#endif
    } else {
#ifdef SDOV_PLACE
        errors = duo_place_suite(&cases, true);
#elif defined(SDOV_DUO)
        errors = duo_suite(&cases);
#elif defined(SDOV_RESTART)
        errors = restart_suite(&cases);
#elif defined(SDOV_ENGINE)
        debugf("SDOV,FILE,lba=%lu,sectors=2448,contiguous=1,block=1\n", (unsigned long)lba);
        errors = engine_suite(lba, &cases);
#else
#ifdef SDOV_JOIN
        static const char *const names[] = {"serial0", "overlap1", "overlap2", "serial3"};
#elif defined(SDOV_CONSUMER)
        static const char *const names[] = {"off0", "on1", "on2", "off3"};
#elif defined(SDOV_RSP_LIVE)
        static const char *const names[] = {"base0", "live1", "live2", "base3"};
#elif defined(SDOV_RSP_CACHE)
        static const char *const names[] = {"alias0", "clear1", "clear2", "alias3"};
#elif defined(SDOV_RSP_RESIDENT)
        static const char *const names[] = {"base0", "resident1", "resident2", "base3"};
#elif defined(SDOV_RSP_LOOKAHEAD)
        static const char *const names[] = {"serial0", "look1", "look2", "serial3"};
#else
        static const char *const names[] = {"full0", "band1", "band2", "full3"};
#endif
        debugf("SDOV,FILE,lba=%lu,sectors=2448,contiguous=1,block=1\n", (unsigned long)lba);
#ifdef SDOV_CONSUMER
        errors += calibrate_consumer();
#endif
        data_cache_hit_writeback_invalidate(ring, sizeof(ring));
#ifdef SDOV_EXTENT
#ifdef SDOV_RSP
        prepare_rsp_consumer();
#ifdef SDOV_WATCH
        data_cache_hit_writeback_invalidate(engine_words, sizeof(engine_words));
#endif
#endif
        int source_sector = prefill_source(oracle);
        if (source_sector < 0) {
            debugf("SDOV,PREFILL_ERROR,reason=no_distinct_source\n");
            ++errors;
        }
#ifdef SDOV_RSP
        for (unsigned k = HYBRID_PLAN; k <= HYBRID_PLAN && !errors; ++k) {
#else
        for (unsigned k = 0; k < sizeof(extent_plans) / sizeof(extent_plans[0]) && !errors; ++k) {
#endif
            const unsigned bg = 0;
            active_extent = &extent_plans[k];
            debugf("SDOV,EXTENT,kind=%s,jobs=%u\n", active_extent->name, active_extent->jobs);
#elif defined(SDOV_JOIN)
        {
            unsigned bg = BACKGROUND_BYTES;
            background_stride = JOIN_BYTES;
#elif defined(SDOV_VOLUME)
        for (unsigned b = 0; b < sizeof(volumes)/sizeof(volumes[0]) && !errors; ++b) {
            unsigned bg = volumes[b];
            background_stride = 32768;
            debugf("SDOV,VOLUME,bg=%u,burst=%u\n", bg, background_stride);
#elif defined(SDOV_CADENCE)
        for (unsigned b = 0; b < sizeof(intervals)/sizeof(intervals[0]) && !errors; ++b) {
            unsigned bg = BACKGROUND_BYTES;
            background_stride = intervals[b];
            debugf("SDOV,CADENCE,burst=%u\n", background_stride);
#else
        for (unsigned bg = 0; bg <= BACKGROUND_BYTES && !errors; bg += BACKGROUND_BYTES) {
#endif
#ifdef SDOV_WATCH
#ifdef SDOV_RETIRE
            const unsigned watch_cases = 16;
#else
            const unsigned watch_cases = 8;
#endif
            for (unsigned j = 0; j < watch_cases && !errors; ++j) {
                unsigned i = j & 3;
#else
            for (unsigned i = 0; i < 4 && !errors; ++i) {
#endif
#ifdef SDOV_EXTENT
                if (!prefill_scratch(names[i], lba, (unsigned)source_sector)) {
                    ++errors;
                    break;
                }
#endif
                ++cases;
#ifdef SDOV_RETIRE
                errors += !measure(names[i], lba, i == 1 || i == 2, bg,
                                   (i & 1) ^ ((j >> 2) & 1), j >= 8);
#elif defined(SDOV_WATCH)
                errors += !measure(names[i], lba, i == 1 || i == 2, bg, (i & 1) ^ (j >> 2));
#elif defined(SDOV_RSP_LOOKAHEAD)
                errors += !measure(names[i], lba, i == 1 || i == 2, bg);
#elif defined(SDOV_CONSUMER)
                errors += !measure(names[i], lba, bg, i == 1 || i == 2);
#else
                errors += !measure(names[i], lba, i == 0 || i == 3, bg);
#endif
            }
        }
#endif
    }
    if (mounted)
        debug_close_sdfs();
    if (release_card && !firmware_sd_op(0, NULL)) {
        debugf("SDOV,CLEANUP_ERROR,reason=sd_deinit\n");
        ++errors;
    }
    t64_status_update(&(t64_status_data){
        .phase = reason ? "SD overlap unavailable" : errors ? "SD overlap failed" : "SD overlap complete",
    });
    debugf("SDOV,END,mode=%s,cases=%u,errors=%u\n", reason ? "fallback" : "image_c", cases, errors);
    for (;;) {
        sc64aux_poll();
        wait_ms(10);
    }
}
#endif
