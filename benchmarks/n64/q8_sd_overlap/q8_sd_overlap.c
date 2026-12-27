#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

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

static unsigned band_size(unsigned band)
{
    return band < GATE_BANDS ? GATE_BYTES : DOWN_BYTES;
}

static unsigned burst_size(unsigned offset, unsigned remaining)
{
    unsigned page_left = PI_PAGE - offset % PI_PAGE;
    unsigned bytes = remaining < PI_LIMIT ? remaining : PI_LIMIT;
    return bytes < page_left ? bytes : page_left;
}

/* Each arm repeats the same exact 64 KiB payload. Shorter bursts only
 * change how often the guest can poll, refill and release an expert band. */
#if defined(SDOV_CADENCE) || !defined(__mips__)
static const unsigned intervals[] = {16384, 32768, PI_LIMIT};
static unsigned background_offset(unsigned pos)
{
    return ROM_OFFSET + pos % PI_LIMIT;
}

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

static unsigned releases_at(unsigned band_end, bool full)
{
    return full ? JOBS : (band_end + JOB_BYTES - 1) / JOB_BYTES;
}

static unsigned jobs_to_send(unsigned sent, unsigned observed)
{
    unsigned room = RING_USABLE - (sent - observed);
    unsigned remaining = JOBS - sent;
    return remaining < room ? remaining : room;
}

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

#ifndef __mips__
#include <assert.h>

int main(int argc, char **argv)
{
    assert(argc == 2);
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

    for (unsigned stride = 1; stride <= RING_USABLE; ++stride) {
        unsigned sent = 0, observed = 0;
        while (observed < JOBS) {
            sent += jobs_to_send(sent, observed);
            assert(sent - observed <= RING_USABLE && sent <= JOBS);
            unsigned step = sent - observed < stride ? sent - observed : stride;
            unsigned raw = (((observed + step) % RING_SLOTS) << 16) | 0x80000000u;
            assert(head_advance(observed, raw) == step);
            observed += step;
        }
    }
    printf("SDOV,HOST,jobs=%u,bands=%u,page_splits=%u,ring_patterns=%u\n",
           JOBS, BANDS, splits, RING_USABLE);
    return 0;
}

#else

#include <libdragon.h>
#include <fatfs/ff.h>
#include <malloc.h>
#include "../common/t64_status.h"
#include "../crash_recovery.h"
#include "../sc64aux.h"

#define ROM_PI 0x10000000u
#define PI_REG(offset) (*(volatile uint32_t *)(0xa4600000u + (offset)))
#define CART_REG(addr) (*(volatile uint32_t *)(0xa0000000u + (addr)))
enum {
    FAST_CTL = 0x1fff0040, SL_CTL = 0x1fff0050, SL_TAIL = 0x1fff0054, SL_RING = 0x1fff0800,
    FW_STATUS = 0x1fff0000, FW_ARG0 = 0x1fff0004, FW_ARG1 = 0x1fff0008,
    LIST_ON = 1u << 31, LIST_ERROR = 1u << 30, LIST_BUSY = 1u << 15,
    RECORD_CAPACITY = 512,
};

typedef struct { uint32_t start, end; } span;
typedef enum { PUB, HEAD, PI_EXPERT, PI_BACKGROUND } event_kind;
typedef struct {
    span time;
    unsigned first, n, offset, part;
    event_kind kind;
} event;
typedef struct {
    uint32_t start, end, issue, observe;
    unsigned used, polls;
    bool overflow;
} case_result;

static event events[RECORD_CAPACITY];
static _Alignas(16) uint32_t ring[4 * RING_SLOTS];
static uint8_t *oracle, *expert, *background;
static uint32_t boot_timing[4];
static bool timing_tuned, list_active, fast_armed;
#ifdef SDOV_CADENCE
static unsigned background_stride;
_Static_assert(RECORD_CAPACITY >= 2 * JOBS + 37 + BACKGROUND_BYTES / 16384,
               "capture must fit even if every job gets its own publication and observation");
#endif

static inline uint32_t stamp(void)
{
    uint32_t v;
    __asm__ volatile(".set push\n\t.set noreorder\n\tmfc0 %0,$9\n\tnop\n\tnop\n\t.set pop"
                     : "=r"(v) :: "memory");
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
    bool ok = idle && !(*PI_STATUS & 4);
    *PI_STATUS = ok ? 2 : 3;
    return ok;
}

static bool stop_and_disarm(void)
{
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

/* Use the ordinary file read to obtain independent MCU/firmware reference
 * bytes. The cluster walk binds raw descriptor sectors to that same file. */
static const char *prepare_oracle(uint32_t *lba)
{
    FIL file;
    if (f_open(&file, "Tensor64 N1.z64", FA_READ) != FR_OK)
        return "file_open";
    const char *reason = "extent";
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
    reason = "oracle_read";
    UINT got;
    if (f_lseek(&file, 0) == FR_OK && f_read(&file, oracle, SD_BYTES, &got) == FR_OK &&
        got == SD_BYTES) {
        *lba = (uint32_t)start;
        reason = NULL;
    }
finish:
    if (f_close(&file) != FR_OK)
        reason = "file_close";
    return reason;
}

static bool add_event(case_result *r, event e)
{
    if (r->used == RECORD_CAPACITY) {
        r->overflow = true;
        return false;
    }
    events[r->used++] = e;
    return true;
}

static bool publish(case_result *r, uint32_t lba, unsigned sent, unsigned jobs)
{
    span elapsed = {.start = stamp()};
    volatile uint32_t *words = UncachedAddr(ring);
    for (unsigned j = sent; j < sent + jobs; ++j) {
        unsigned slot = j % RING_SLOTS;
        words[4 * slot] = (JOB_SECTORS - 1) << 4 | 5;
        words[4 * slot + 1] = CART_SCRATCH + j * JOB_BYTES;
        words[4 * slot + 2] = JOB_BYTES;
        words[4 * slot + 3] = lba + j * JOB_SECTORS;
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
    uint32_t status;
    span elapsed = {.start = stamp()};
    bool ok = cart_read(SL_CTL, &status);
    elapsed.end = stamp();
    ++r->polls;
    r->observe += elapsed.end - elapsed.start;
    if (!ok || !(status & LIST_ON) || (status & LIST_ERROR))
        return false;
    unsigned first = *observed;
    unsigned count = head_advance(first, status);
    if (count > sent - first || (status & 63) != sent % RING_SLOTS)
        return false;
    *observed += count;
    return !count || add_event(r, (event){.time = elapsed, .first = first, .n = count,
                                         .offset = (status >> 16) & 63, .kind = HEAD});
}

static bool run_case(case_result *r, uint32_t lba, bool full, unsigned bg_bytes)
{
    unsigned observed = 0, sent = 0, band = 0, part = 0;
    unsigned offset = 0, band_end = band_size(0), bg = 0;
    r->start = stamp();
    while (observed < JOBS || band < BANDS || bg < bg_bytes) {
        if (stamp() - r->start >= TICKS_FROM_MS(2500))
            return false;
        unsigned jobs = jobs_to_send(sent, observed);
        if (jobs && !publish(r, lba, sent, jobs))
            return false;
        sent += jobs;
        if (band < BANDS && observed >= releases_at(band_end, full)) {
            unsigned cart_offset = CART_SCRATCH + offset;
            unsigned n = burst_size(cart_offset, band_end - offset);
            event e = {.kind = PI_EXPERT, .first = band, .part = part, .offset = cart_offset, .n = n};
            if (!dma(expert + offset, ROM_PI + cart_offset, n, true, true, &e.time) || !add_event(r, e))
                return false;
            offset += n;
            ++part;
            if (offset == band_end) {
                if (++band < BANDS)
                    band_end += band_size(band);
                part = 0;
            }
        } else if (bg < bg_bytes) {
#ifdef SDOV_CADENCE
            event e = {.kind = PI_BACKGROUND, .first = bg / background_stride,
                       .offset = background_offset(bg), .n = background_stride};
#else
            event e = {.kind = PI_BACKGROUND, .first = bg / PI_LIMIT, .offset = ROM_OFFSET, .n = PI_LIMIT};
#endif
            if (!dma(background + bg, ROM_PI + e.offset, e.n, true, true, &e.time) ||
                !add_event(r, e))
                return false;
            bg += e.n;
        } else {
            wait_ticks(TICKS_FROM_US(50));
        }
        if (observed < sent && !poll(r, &observed, sent))
            return false;
    }
    return true;
}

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
            debugf("SDOV,HEAD,case=%s,bg=%u,first=%u,jobs=%u,lo=%lu,hi=%lu,head=%u\n",
                   name, bg, e->first, e->n, lo, hi, e->offset);
            break;
        default:
            debugf("SDOV,PI,case=%s,bg=%u,kind=%s,index=%u,part=%u,offset=0x%08x,bytes=%u,start=%lu,end=%lu\n",
                   name, bg, e->kind == PI_EXPERT ? "expert" : "background",
                   e->first, e->part, e->offset, e->n, lo, hi);
            break;
        }
    }
}

static bool measure(const char *name, uint32_t lba, bool full, unsigned bg)
{
    case_result r = {0};
#ifdef SDOV_CADENCE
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
    uint32_t fast;
    fast_armed = true;
    bool armed = cart_write(FAST_CTL, 0x53430006u) &&
                 cart_read(FAST_CTL, &fast) && (fast >> 16) == 0x5b06;
    bool ok = armed && open_empty_list() && run_case(&r, lba, full, bg);
    r.end = stamp();
    bool cleanup_failed = !stop_and_disarm();
    if (cleanup_failed)
        recovery_disarm();
    enable_interrupts();

    unsigned sd_bad = 0, pi_bad = 0;
    if (ok) {
        for (unsigned i = 0; i < SD_BYTES; ++i)
            sd_bad += oracle[i] != expert[i];
        for (unsigned i = 0; i < bg; i += PI_LIMIT)
            pi_bad += background_bad(background + i);
#ifdef SDOV_CADENCE
        sd_bad += guard_errors(expert, SD_BYTES);
        pi_bad += guard_errors(background, bg);
#endif
    }
    bool disarmed = !list_active && !fast_armed && !timing_tuned;
    unsigned errors = !ok + cleanup_failed + (sd_bad != 0) + (pi_bad != 0);
    debugf("SDOV,CASE,case=%s,bg=%u,lba=%lu,start=%lu\n",
           name, bg, (unsigned long)lba, (unsigned long)r.start);
    report_events(&r, name, bg);
    debugf("SDOV,CASE_END,case=%s,bg=%u,end=%lu,issue=%lu,observe=%lu,total=%lu,polls=%u,"
           "sd_bad=%u,pi_bad=%u,disarmed=%d,overflow=%d,errors=%u\n",
           name, bg, (unsigned long)r.end, (unsigned long)r.issue, (unsigned long)r.observe,
           (unsigned long)(r.end - r.start), r.polls, sd_bad, pi_bad, disarmed, r.overflow, errors);
    return errors == 0;
}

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
    bool present = open_empty_list();
    recovery_disarm();
    return present ? NULL : "list_unsupported";
}

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("q8_sd_overlap", T64_BUILD_SHA);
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
#ifdef SDOV_CADENCE
    debugf("SDOV,CADENCE_PLAN,background=2097152,bursts=16384/32768/65536,guard=16\n");
#endif

    bool mounted = false;
    bool release_card = false;
    uint32_t lba = 0;
    if (!reason && get_memory_size() < 8 * 1024 * 1024)
        reason = "expansion_pak";
    if (!reason) {
        oracle = malloc_uncached_aligned(16, SD_BYTES);
#ifdef SDOV_CADENCE
        expert = malloc_uncached_aligned(4096, SD_BYTES + 4096 + 16);
        background = malloc_uncached_aligned(4096, BACKGROUND_BYTES + 4096 + 16);
        if (expert) expert += 4096;
        if (background) background += 4096;
#else
        expert = malloc_uncached_aligned(4096, SD_BYTES);
        background = malloc_uncached_aligned(4096, BACKGROUND_BYTES);
#endif
        if (!oracle || !expert || !background)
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
            else
                reason = prepare_oracle(&lba);
        }
    }

    unsigned cases = 0, errors = 0;
    if (reason) {
        debugf("SDOV,UNSUPPORTED,reason=%s\n", reason);
    } else {
        static const char *const names[] = {"full0", "band1", "band2", "full3"};
        debugf("SDOV,FILE,lba=%lu,sectors=2448,contiguous=1,block=1\n", (unsigned long)lba);
        data_cache_hit_writeback_invalidate(ring, sizeof(ring));
#ifdef SDOV_CADENCE
        for (unsigned b = 0; b < sizeof(intervals)/sizeof(intervals[0]) && !errors; ++b) {
            unsigned bg = BACKGROUND_BYTES;
            background_stride = intervals[b];
            debugf("SDOV,CADENCE,burst=%u\n", background_stride);
#else
        for (unsigned bg = 0; bg <= BACKGROUND_BYTES && !errors; bg += BACKGROUND_BYTES) {
#endif
            for (unsigned i = 0; i < 4 && !errors; ++i) {
                ++cases;
                errors += !measure(names[i], lba, i == 0 || i == 3, bg);
            }
        }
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
