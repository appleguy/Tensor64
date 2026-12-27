/* Image C dual workload: independent SD list beside the lean dense head. */
enum {
    MIX_SECTOR = 512, MIX_SECTORS = 2448, MIX_BYTES = MIX_SECTOR * MIX_SECTORS,
    MIX_SLAB = 128, MIX_GUARD = 16, MIX_WINDOWS = 3, MIX_JOBS = 33,
    MIX_SL_CTL = 0x1fff0050, MIX_SL_TAIL = 0x1fff0054, MIX_SL_RING = 0x1fff0800,
    MIX_OPEN = 0x6201, MIX_CLOSE = 0x6202,
};
static const unsigned mixed_offsets[MIX_WINDOWS] = {4896, 7344, 4896};
static const uint32_t mixed_cart[MIX_WINDOWS] = {0x02000000, 0x02140000, 0x02280000};
/* Same hybrid cuts as q8_sd_overlap. A 256-sector job encodes as 0xff5. */
static const unsigned mixed_cuts[] = {
    0, 102, 358, 614, 870, 1126, 1382, 1638, 1894, 2150, 2380, MIX_SECTORS,
};
_Static_assert(MIX_JOBS == MIX_WINDOWS * (sizeof(mixed_cuts) / sizeof(mixed_cuts[0]) - 1) &&
               MIX_JOBS < 63, "one publication without ring wrap");
_Static_assert(MIX_BYTES <= 0x140000 && 0x02280000 + MIX_BYTES < 0x03800000,
               "SD scratch separated from ROM, adjacent windows and USB");

static void mixed_descriptors(uint32_t *words, const uint32_t lba[MIX_WINDOWS])
{
    for (unsigned window = 0; window < MIX_WINDOWS; ++window) {
        for (unsigned j = 0; j < MIX_JOBS / MIX_WINDOWS; ++j) {
            unsigned sector = mixed_cuts[j], n = mixed_cuts[j+1] - sector;
            *words++ = ((n-1) << 4) | 5;
            *words++ = mixed_cart[window] + sector * MIX_SECTOR;
            *words++ = n * MIX_SECTOR;
            *words++ = lba[window] + sector;
        }
    }
}

#ifndef __mips__
static bool mixed_host_plan(void)
{
    const uint32_t lba[] = {100000 + 4896, 100000 + 7344, 100000 + 4896};
    uint32_t words[4 * MIX_JOBS];
    mixed_descriptors(words, lba);
    for (unsigned w = 0; w < MIX_WINDOWS; ++w) {
        unsigned sectors = 0;
        for (unsigned j = 0; j < 11; ++j) {
            const uint32_t *job = &words[4 * (11*w+j)];
            const unsigned expected = j == 0 ? 102 : j == 9 ? 230 : j == 10 ? 68 : 256;
            if (job[0] != ((expected-1) << 4 | 5) || job[1] != mixed_cart[w] + sectors*512 ||
                job[2] != expected*512 || job[3] != lba[w] + sectors)
                return false;
            sectors += expected;
        }
        if (sectors != MIX_SECTORS)
            return false;
    }
    return true;
}
#else
#include <fatfs/ff.h>

enum {
    MIX_FW_STATUS = 0x1fff0000, MIX_FW_ARG0 = 0x1fff0004, MIX_FW_ARG1 = 0x1fff0008,
    MIX_LIST_ON = 1u << 31, MIX_LIST_ERROR = 1u << 30, MIX_LIST_BUSY = 1u << 15,
    MIX_TRACE_BASE = 0x1ffe1000, MIX_TRACE_LIMIT = 2560,
};
typedef struct { uint32_t lo, hi; } mix_span;
typedef struct { mix_span time; unsigned index; uint32_t raw; } mix_poll;
typedef struct {
    mix_span mark[2], post, head;
    uint32_t start, end, fast;
    unsigned observed, polls, kept, events, trace_reg, vi_in, vi_out;
    bool stable, clear, fast_sampled, fast_ok, trace_dumped;
    unsigned bytes_bad[MIX_WINDOWS], guard_bad[MIX_WINDOWS];
    mix_poll visits[MIX_JOBS + 1];
} mix_case;

static uint8_t *mixed_oracle[2], *mixed_slab;
static uint32_t mixed_lba[MIX_WINDOWS];
static unsigned mixed_poison[2];
static bool mixed_list, mixed_record, mixed_mounted, mixed_release, mixed_usable;
static _Alignas(16) uint32_t mixed_ring[4 * MIX_JOBS];
static _Alignas(16) uint16_t mixed_trace[2 * MIX_TRACE_LIMIT];

static bool mixed_write(uint32_t addr, uint32_t value)
{
    if (t64_pi_read() != profile_boot || !profile_pi_idle())
        return false;
    *(volatile uint32_t *)(uintptr_t)(0xa0000000u | addr) = value;
    MEMORY_BARRIER();
    return profile_pi_idle();
}

static bool mixed_dma(void *ram, uint32_t cart, unsigned bytes, bool input)
{
    if (t64_pi_read() != profile_boot || !profile_pi_idle())
        return false;
    *PI_DRAM_ADDR = (uintptr_t)ram & 0x1fffffffu;
    *PI_CART_ADDR = cart;
    MEMORY_BARRIER();
    if (input)
        *PI_WR_LEN = bytes - 1;
    else
        *PI_RD_LEN = bytes - 1;
    bool ok = profile_pi_idle();
    *PI_STATUS = ok ? 2 : 3;
    MEMORY_BARRIER();
    return ok;
}

static bool mixed_fw_wait(void)
{
    uint32_t state, start = count_read();
    do {
        if (!profile_cart_read(MIX_FW_STATUS, &state) ||
            count_read() - start > TICKS_FROM_MS(250))
            return false;
    } while (state >> 31);
    return !(state & (1u << 30));
}

static bool mixed_fw_sd(unsigned op, uint32_t *flags)
{
    return mixed_fw_wait() && mixed_write(MIX_FW_ARG0, 0) &&
           mixed_write(MIX_FW_ARG1, op) && mixed_write(MIX_FW_STATUS, 'i') &&
           mixed_fw_wait() && (!flags || profile_cart_read(MIX_FW_ARG1, flags));
}

static const char *mixed_read_oracles(void)
{
    FIL f;
    if (f_open(&f, "Tensor64 N1.z64", FA_READ) != FR_OK)
        return "file_open";
    const char *reason = "extent";
    const FATFS *fs = f.obj.fs;
    const unsigned csize = fs->csize, first = f.obj.sclust;
    const unsigned required = (mixed_offsets[1] + MIX_SECTORS) * MIX_SECTOR;
#if FF_MAX_SS != FF_MIN_SS
    if (fs->ssize != MIX_SECTOR)
        goto done;
#else
    _Static_assert(FF_MAX_SS == MIX_SECTOR, "512-byte SD sectors");
#endif
    if (!csize || first < 2 || f_size(&f) < required)
        goto done;
    const unsigned cluster_bytes = csize * MIX_SECTOR;
    const unsigned clusters = (required + cluster_bytes - 1) / cluster_bytes;
    const uint64_t lba = (uint64_t)fs->database + (uint64_t)(first-2) * csize;
    if ((uint64_t)first + clusters > fs->n_fatent ||
        lba + required / MIX_SECTOR > (1ull << 32))
        goto done;
    for (unsigned i = 0; i < clusters; ++i) {
        uint8_t byte;
        UINT got;
        if (f_lseek(&f, i * cluster_bytes) != FR_OK ||
            f_read(&f, &byte, 1, &got) != FR_OK || got != 1 || f.clust != first + i)
            goto done;
    }
    reason = "oracle_read";
    for (unsigned i = 0; i < 2; ++i) {
        UINT got;
        if (f_lseek(&f, mixed_offsets[i] * MIX_SECTOR) != FR_OK ||
            f_read(&f, mixed_oracle[i], MIX_BYTES, &got) != FR_OK || got != MIX_BYTES)
            goto done;
    }
    for (unsigned i = 0; i < MIX_WINDOWS; ++i)
        mixed_lba[i] = (uint32_t)(lba + mixed_offsets[i]);
    reason = NULL;
done:
    return f_close(&f) == FR_OK ? reason : "file_close";
}

/* As in the extent fixture, pick a repeated stock read proven to differ
 * from every same-position destination sector, including the short tail. */
static bool mixed_find_poison(unsigned source)
{
    const uint8_t *data = mixed_oracle[source];
    for (unsigned from = 1; from + MIX_SLAB <= MIX_SECTORS; ++from) {
        if (from % MIX_SLAB == 0)
            continue;
        unsigned i = 0;
        for (; i < MIX_SECTORS; ++i)
            if (!memcmp(data + (from + i % MIX_SLAB) * MIX_SECTOR,
                        data + i * MIX_SECTOR, MIX_SECTOR))
                break;
        if (i == MIX_SECTORS) {
            mixed_poison[source] = from;
            return true;
        }
    }
    return false;
}

static bool mixed_readback(unsigned window, bool prefill, unsigned *bad, unsigned *guard)
{
    const unsigned source = window % 2;
    const uint8_t *oracle = mixed_oracle[source];
    const unsigned poison = mixed_poison[source];
    *bad = *guard = 0;
    for (unsigned sector = 0; sector < MIX_SECTORS; sector += MIX_SLAB) {
        unsigned n = MIX_SECTORS - sector;
        if (n > MIX_SLAB)
            n = MIX_SLAB;
        unsigned bytes = n * MIX_SECTOR, offset = sector * MIX_SECTOR;
        uint32_t cart = 0x10000000u + mixed_cart[window] + offset;
        if (prefill && !(mixed_fw_wait() && mixed_write(MIX_FW_ARG0, mixed_lba[window] + poison) &&
                        mixed_write(MIX_FW_ARG1, 0) && mixed_write(MIX_FW_STATUS, 'I') &&
                        mixed_fw_wait() && mixed_write(MIX_FW_ARG0, cart) &&
                        mixed_write(MIX_FW_ARG1, n) && mixed_write(MIX_FW_STATUS, 's') &&
                        mixed_fw_wait()))
            return false;
        const uint8_t *want = oracle + (prefill ? poison * MIX_SECTOR : offset);
        for (unsigned i = 0; i < bytes; ++i)
            mixed_slab[i] = want[i] ^ 0xffu;
        memset(mixed_slab - MIX_GUARD, 0x5a, MIX_GUARD);
        memset(mixed_slab + bytes, 0xa5, MIX_GUARD);
        if (!mixed_dma(mixed_slab, cart, bytes, true))
            return false;
        for (unsigned i = 0; i < bytes; ++i)
            *bad += mixed_slab[i] != want[i];
        for (int i = 0; i < MIX_GUARD; ++i) {
            *guard += mixed_slab[i-MIX_GUARD] != 0x5a;
            *guard += mixed_slab[bytes+i] != 0xa5;
        }
    }
    return !*bad && !*guard;
}

static bool mixed_stop(void)
{
    if (!profile_pi_idle() || t64_pi_set(profile_boot) != profile_boot)
        return false;
    if (mixed_record) {
        if (!mixed_write(PIPE_C_TRACE, 0x54000000))
            return false;
        mixed_record = false;
    }
    if (mixed_list) {
        if (!mixed_write(MIX_SL_CTL, 0))
            return false;
        uint32_t status, start = count_read();
        do {
            if (!profile_cart_read(MIX_SL_CTL, &status) || count_read() - start >= TICKS_FROM_MS(500))
                return false;
        } while (status & (MIX_LIST_ON | MIX_LIST_BUSY));
        mixed_list = false;
        wait_ticks(TICKS_FROM_MS(5));
    }
    return true;
}

static void mixed_recover(void)
{
    if (!mixed_stop()) {
        profile_reset_pi();
        if (!mixed_stop())
            for (;;) wait_ms(10);
    }
    pipe_profile_recover();
}

static const char *mixed_init(void)
{
    uint32_t state;
    if (!profile_supported)
        return "sc64_signature";
    if (!profile_cart_read(MIX_SL_CTL, &state) || state & (MIX_LIST_ON | MIX_LIST_BUSY))
        return "list_not_idle";
    mixed_list = true;
    bool present = mixed_write(MIX_SL_CTL, 0x5353) &&
                   profile_cart_read(MIX_SL_CTL, &state) && state == MIX_LIST_ON;
    if (!mixed_stop())
        mixed_recover();
    if (!present)
        return "list_unsupported";
    if (get_memory_size() < 8 * 1024 * 1024)
        return "expansion_pak";
    for (unsigned i = 0; i < 2; ++i)
        mixed_oracle[i] = malloc(MIX_BYTES);
    mixed_slab = malloc_uncached_aligned(2048, MIX_SLAB * MIX_SECTOR + 2048 + MIX_GUARD);
    if (!mixed_oracle[0] || !mixed_oracle[1] || !mixed_slab)
        return "rdram_allocation";
    mixed_slab += 2048;
    if (!mixed_fw_sd(2, &state))
        return "sd_status";
    mixed_release = !(state & 2);
    mixed_mounted = debug_init_sdfs("sd:/", -1);
    if (!mixed_mounted)
        return "sd_mount";
    if (!mixed_fw_sd(2, &state) || (state & 7) != 7)
        return "sd_block_address";
    const char *reason = mixed_read_oracles();
    if (reason)
        return reason;
    if (!mixed_find_poison(0) || !mixed_find_poison(1))
        return "prefill_source";
    t64_crash_recovery_set_pre_crash_hook(mixed_recover);
    sc64aux_set_reboot_hook(mixed_recover);
    mixed_usable = true;
    return NULL;
}

static bool mixed_prefill(const char *name)
{
    for (unsigned i = 0; i < MIX_WINDOWS; ++i) {
        unsigned bad, guard;
        bool ok = mixed_readback(i, true, &bad, &guard);
        REPORT("MIX,PREFILL,case=%s,index=%u,source_lba=%lu,bytes=%u,bad=%u,guard=%u,ok=%d\n",
               name, i, (unsigned long)(mixed_lba[i] + mixed_poison[i%2]),
               MIX_BYTES, bad, guard, ok);
        if (!ok)
            return false;
    }
    return true;
}

static bool mixed_mark(mix_span *time, unsigned tag)
{
    time->lo = count_read();
    bool ok = mixed_write(PIPE_C_TRACE, tag);
    time->hi = count_read();
    return ok;
}

static bool mixed_wait(mix_case *m)
{
    while (m->observed < MIX_JOBS) {
        mix_poll p = {.time.lo = count_read(), .index = m->polls++};
        bool ok = profile_cart_read(MIX_SL_CTL, &p.raw);
        p.time.hi = count_read();
        unsigned head = (p.raw >> 16) & 63;
        if (!ok || !(p.raw & MIX_LIST_ON) || p.raw & MIX_LIST_ERROR ||
            (p.raw & 63) != MIX_JOBS || head < m->observed || head > MIX_JOBS)
            return false;
        if (head != m->observed || p.index == 0)
            m->visits[m->kept++] = p;
        m->observed = head;
        if (head == MIX_JOBS) {
            m->head = p.time;
            return !(p.raw & MIX_LIST_BUSY);
        }
        if (p.time.hi - m->post.hi >= TICKS_FROM_MS(1000))
            return false;
        wait_ticks(TICKS_FROM_US(50));
    }
    return true;
}

static bool mixed_begin(mix_case *m, bool concurrent)
{
    if (!profile_pi_idle() || t64_pi_set(profile_boot) != profile_boot)
        return false;
    mixed_list = true;
    uint32_t state;
    mixed_descriptors(mixed_ring, mixed_lba);
    data_cache_hit_writeback(mixed_ring, sizeof(mixed_ring));
    if (!mixed_write(MIX_SL_CTL, 0x5353) || !profile_cart_read(MIX_SL_CTL, &state) ||
        state != MIX_LIST_ON ||
        !mixed_dma(mixed_ring, MIX_SL_RING, sizeof(mixed_ring), false))
        return false;
    mixed_record = true;
    if (!mixed_write(PIPE_C_TRACE, 0x540b0000) || !mixed_mark(&m->mark[0], MIX_OPEN))
        return false;
    m->vi_in = *(volatile uint32_t *)0xa4400010u & 1023u;
    m->start = m->post.lo = count_read();
    bool posted = mixed_write(MIX_SL_TAIL, MIX_JOBS);
    m->post.hi = count_read();
    return posted && (concurrent || mixed_wait(m)) && t64_pi_set(PIPE_C_TUNED) == PIPE_C_TUNED;
}

static bool mixed_snapshot(mix_case *m)
{
    wait_ticks(TICKS_FROM_US(6));
    for (unsigned i = 0; i < 8; ++i) {
        uint32_t a,b;
        if (!profile_cart_read(PIPE_C_TRACE, &a) || !profile_cart_read(PIPE_C_TRACE, &b))
            return false;
        unsigned reg = b >> 16, next = reg & 0x1fff;
        if ((a >> 16) == reg && !(reg & 1)) {
            m->stable = true;
            m->trace_reg = reg;
            if ((reg & 0x6000) || next <= 0x800 || next > 0x1c00)
                return false;
            m->events = (next - 0x800) / 2;
            return true;
        }
    }
    return false;
}

static bool mixed_end(mix_case *m, bool ok)
{
    bool boot = profile_pi_idle() && t64_pi_set(profile_boot) == profile_boot;
    ok = ok && boot && mixed_wait(m);
    m->end = count_read();
    m->vi_out = *(volatile uint32_t *)0xa4400010u & 1023u;
    if (ok && mixed_mark(&m->mark[1], MIX_CLOSE)) {
        m->fast_sampled = true;
        m->fast_ok = profile_cart_read(PIPE_C_FAST, &m->fast) && (m->fast >> 16) == 0x5b06;
        ok = m->fast_ok && mixed_snapshot(m);
    } else {
        ok = false;
    }
    bool stopped = mixed_stop();
    if (!stopped)
        mixed_recover();
    uint32_t reset;
    m->clear = stopped && profile_cart_read(PIPE_C_TRACE, &reset) && (reset >> 16) == 0x0800;
    m->trace_dumped = ok && m->clear &&
                      mixed_dma(UncachedAddr(mixed_trace), MIX_TRACE_BASE, (m->events * 4 + 15u) & ~15u, true);
    return m->trace_dumped;
}

static void mixed_report(const mix_case *m, unsigned pass, const char *name, bool ok)
{
    REPORT("MIX,CASE,pass=%u,case=%s,start=%lu,post_lo=%lu,post_hi=%lu,guest_done=%lu,"
           "head_lo=%lu,head_hi=%lu,end=%lu,total=%lu,fast=0x%08lx,ok=%d\n",
           pass, name, (unsigned long)m->start, (unsigned long)m->post.lo,
           (unsigned long)m->post.hi, (unsigned long)m->head.hi, (unsigned long)m->head.lo,
           (unsigned long)m->head.hi, (unsigned long)m->end, (unsigned long)(m->end-m->start),
           (unsigned long)m->fast, ok);
    REPORT("MIX,TRACE,case=%s,vi_in=%u,vi_out=%u,stable=%d,clear=%d,reg=0x%04x,fast_sampled=%d,fast_ok=%d,dumped=%d\n",
           name, m->vi_in, m->vi_out, m->stable, m->clear, m->trace_reg,
           m->fast_sampled, m->fast_ok, m->trace_dumped);
    REPORT("MIX,POLLS,case=%s,total=%u,retained=%u,head=%u\n", name, m->polls, m->kept, m->observed);
    for (unsigned i = 0; i < m->kept; ++i) {
        const mix_poll *p = &m->visits[i];
        REPORT("MIX,POLL,case=%s,index=%u,lo=%lu,hi=%lu,status=0x%08lx,head=%u\n", name, p->index,
               (unsigned long)p->time.lo, (unsigned long)p->time.hi, (unsigned long)p->raw, (unsigned)(p->raw >> 16)&63u);
    }
    for (unsigned i = 0; i < 2; ++i)
        REPORT("MARK,%s,tag=0x%04x,lo=%lu,hi=%lu\n", name, MIX_OPEN+i,
               (unsigned long)m->mark[i].lo, (unsigned long)m->mark[i].hi);
    if (!m->trace_dumped)
        return;
    REPORT("TRC,%s,events=%u,lost=%u,full=%u,control=0x0b\n", name, m->events,
           (m->trace_reg >> 14) & 1, (m->trace_reg >> 13) & 1);
    const uint16_t *words = UncachedAddr(mixed_trace);
    for (unsigned i = 0; i < m->events;) {
        char line[240] = "TE";
        unsigned length = 2, limit = i + 10;
        while (i < limit && i < m->events) {
            unsigned w = words[2*i], value = words[2*i+1];
            length += snprintf(line + length, sizeof(line) - length, " %u:%u:%u", w>>13, w&8191, value);
            ++i;
        }
        REPORT("%s\n", line);
    }
}
#endif
