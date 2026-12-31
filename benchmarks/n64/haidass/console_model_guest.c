/* Stage B: the whole model on the console. Weights live in cartridge memory;
 * what does not fit is read from the card (queued list reads) every token.
 * Plain blocking loader. HD_LBA is the file's first card sector. */
#include "q4_fold.c"
#include "../sc64aux.h"
#include "../common/t64_status.h"
#include "../crash_recovery.h"
#include <malloc.h>
#include <stdarg.h>
#include "../tinybrain/v8_image_c.h"

#ifndef HD_LBA
#define HD_LBA 15668224u
#endif
#define RECORDER 0x1fff0058u
#define V8L_TAIL_REG 0x1fff0054u
#define V8L_RING_REG 0x1fff0800u
#define CART_BASE 0x10000000u
#define LANDING 0x00060000u        /* offsets from CART_BASE; the ROM must end below this */
#define CACHE 0x000a0000u
#define CACHE_END 0x03fe0000u      /* above: save area and ISViewer */
#define JOB 256u
#define RAM_SPARE 8192u
#define BLOCK_MAX (260 * 512)
#if defined(HD_TOP2) && !defined(HD_PLAIN)
#define USE_TOP 1
#else
#define USE_TOP 0
#endif

struct cost { uint64_t pi, card, rsp; };
static struct cost cost[2];        /* 0 = body, 1 = output layer */
static int in_output;
static uint32_t output_start, card_sectors;

#define HD_TICKS() TICKS_READ()
#ifdef HD_STREAM
#ifndef HD_NO_QUICK
#define HD_QUICK 1
#endif
static void stream_resume(void);
#define HD_BUS_FREE() stream_resume()  /* what was just fetched stays in RDRAM: read on meanwhile */
static void stream_forget(const void *data, size_t bytes);
#define HD_DONE_READING(data, bytes) stream_forget(data, bytes)
#define HD_SMALL_STAYS 1
/* A prompt of several passes asks for output packets after the last. */
static void stream_pass(bool output);
#define HD_PASS(output) stream_pass(output)
#if USE_TOP
#define HD_EMBED_ROW 1                 /* embed() reads one row, not its whole block */
#endif
#endif
#include "att_console.h"
#include "haidass_fixed.c"

static const int prompt[] = {28, 1498, 314, 63, 17750, 92, 30, 11231, 199, 1584, 308, 263, 3532,
                             280, 5988, 31, 28, 1498, 314, 63, 499, 92, 10718, 28, 1498, 314, 63,
                             17750, 92, 30, 549, 8231, 199};
enum { PROMPT = sizeof prompt / sizeof *prompt, ANSWER = 12 };

static struct v8_image_c card;
static uint32_t where[HD_TOP_BLOCKS], size[HD_TOP_BLOCKS], cached[HD_TOP_BLOCKS];  /* cached: cart offset or 0 */
static uint8_t *in_ram[HD_TOP_BLOCKS];                                 /* whole block in RDRAM, or NULL */
static _Alignas(16) uint8_t block_buffer[BLOCK_MAX];
static _Alignas(16) uint8_t index_buffer[8 * 512];
static uint32_t tail;                  /* list jobs queued so far; the card counts them modulo 64 */
static HdState state;

/* The USB log passes through cartridge memory that holds weights, and must not
 * run beside the card list: keep lines here and print them once the list is off. */
static char note[16384];
static unsigned noted;
static bool list_on;
static uint32_t fast_since;           /* when the cartridge's fast mode was last written */

static void __attribute__((format(printf, 1, 2))) say(const char *format, ...)
{
    va_list args;
    va_start(args, format);
    const int n = vsnprintf(note + noted, sizeof note - noted, format, args);
    va_end(args);
    if (n > 0) noted = noted + n < sizeof note ? noted + n : sizeof note - 1;
}

static void print_notes(void)
{
    for (char *line = note; *line;) {
        char *end = strchr(line, '\n');
        const int n = end ? end - line + 1 : (int)strlen(line);
        debugf("%.*s", n, line);
        line += n;
    }
}

static void stream_pause(void);

static void __attribute__((noreturn)) hd_die(const char *what, unsigned a)
{
    stream_pause();
    const uint32_t list = card.active ? v8c_peek(&card, V8C_LIST) : 0;
    if (list_on) {
        v8c_poke(&card, V8C_LIST, 0);
        wait_ms(5);
        v8c_poke(&card, V8C_MODE, 0x53430000u);
    }
    v8c_poke(&card, RECORDER, 0);
    print_notes();
    debugf("TBHD,FAIL,%s,%u,sd=%08lx,list=%08lx\n", what, a, (unsigned long)card.last_sd, (unsigned long)list);
    for (;;) { sc64aux_poll(); wait_ms(1); }
}

/* The capture tool sends the tag back when it is ready to listen. */
static void wait_start(void)
{
    uint32_t seen = sc64aux_irq_count();
    debugf("TBHD,READY,aux=54424844\n");
    for (;;) {
        const uint32_t now = sc64aux_irq_count();
        if (now != seen) {
            const uint32_t message = sc64aux_last_message();
            if (now == sc64aux_irq_count()) {
                if (message == 0x54424844u) break;
                seen = now;
            }
        }
        wait_ms(1);
    }
    debugf("TBHD,START,aux=54424844\n");
}

static void pi_copy(void *ram, uint32_t offset, uint32_t bytes)
{
    data_cache_hit_writeback_invalidate(ram, bytes);
    if (!list_on) {                /* PWD0 reads need the cartridge's fast mode; it stays on with the list */
        v8c_poke(&card, V8C_MODE, 0x53430006u);
        if ((v8c_peek(&card, V8C_MODE) >> 16) != 0x5b06) hd_die("fast", offset);
    } else if (v8c_clock() - fast_since > TICKS_FROM_MS(4000)) {
        /* Fast mode expires after 2^30 cartridge clocks (10.7 s); PWD0 reads then return garbage. */
        if ((v8c_peek(&card, V8C_MODE) >> 16) != 0x5b06) hd_die("fast_lost", offset);
        v8c_poke(&card, V8C_MODE, 0x53430006u);
        fast_since = v8c_clock();
    }
    v8c_tune(V8C_PWD0);
    v8c_idle(&card);
    dma_read_raw_async(ram, CART_BASE + offset, bytes);
    v8c_idle(&card);
    *PI_STATUS = 2;
    MEMORY_BARRIER();
    v8c_idle(&card);
    v8c_tune(V8C_BOOT);
    if (!list_on) {
        v8c_poke(&card, V8C_MODE, 0x53430000u);
        if ((v8c_peek(&card, V8C_MODE) >> 16) != 0x5b00) hd_die("fast_off", offset);
    }
}

/* Ordinary commands, setup only: file sectors into cartridge memory. */
static void card_to_cart(uint32_t sector, uint32_t count, uint32_t offset)
{
    while (count) {
        const uint32_t n = count < JOB ? count : JOB;
        if (!v8c_command(&card, 'I', HD_LBA + sector, 0) ||
            !v8c_command(&card, 's', CART_BASE + offset, n))
            hd_die("read", sector);
        sector += n; count -= n; offset += n * 512;
    }
}

/* List jobs finished so far. Look at the card at least once every 60 jobs, or
 * its 6-bit counter wraps unseen. The bus must be idle, at the boot timing. */
static uint32_t jobs_seen;             /* jobs the card has started */
static uint32_t jobs_finished(void)
{
    const uint32_t status = v8c_peek(&card, V8C_LIST);
    if (status & 0x40000000u) hd_die("list_error", jobs_seen);
    jobs_seen += ((status >> 16) - jobs_seen) & 63;
    return jobs_seen - (status & 0x8000u ? 1 : 0);
}

/* Queue one read; the card sees it at the next write of V8L_TAIL_REG. */
static void job_queue(uint32_t sector, uint32_t count, uint32_t offset)
{
    const uint32_t slot = V8L_RING_REG + 16 * (tail & 63);
    v8c_poke(&card, slot, ((count - 1) << 4) | 5);
    v8c_poke(&card, slot + 4, offset);
    v8c_poke(&card, slot + 8, count * 512);
    v8c_poke(&card, slot + 12, HD_LBA + sector);
    tail++;
}

static void list_wait(uint32_t sector)
{
    const uint32_t start = v8c_clock();
    while (jobs_finished() != tail)
        if (v8c_clock() - start > TICKS_FROM_MS(5000)) hd_die("list_timeout", sector);
}

/* One queued job at a time, blocking. */
static void list_read(uint32_t sector, uint32_t count, uint32_t offset)
{
    while (count) {
        const uint32_t n = count < JOB ? count : JOB;
        job_queue(sector, n, offset);
        v8c_poke(&card, V8L_TAIL_REG, tail & 63);
        list_wait(sector);
        sector += n; count -= n; offset += n * 512;
    }
}

#ifdef HD_CHECK
/* Diagnostic: every block must read the same as the first time. On a mismatch,
 * read it again and stop with both versions' first differing word. */
static uint32_t first_sum[HD_BLOCKS], checked;
static uint8_t seen[HD_BLOCKS];
static _Alignas(16) uint8_t again[BLOCK_MAX];

static uint32_t sum_words(const void *data, uint32_t bytes)
{
    const uint32_t *w = data;
    uint32_t sum = 0;
    for (uint32_t i = 0; i < bytes / 4; i++) sum = (sum << 1 | sum >> 31) + w[i];
    return sum;
}

static void check_block(unsigned block, const uint8_t *data, uint32_t offset, uint32_t bytes)
{
    const uint32_t sum = sum_words(data, bytes);
    checked++;
    if (!seen[block]) { seen[block] = 1; first_sum[block] = sum; return; }
    if (sum == first_sum[block]) return;
    say("TBHD,DIFF,block=%u,offset=%08lx,bytes=%lu,read=%lu,pos=%d,in_ram=%d\n", block, (unsigned long)offset,
        (unsigned long)bytes, (unsigned long)checked, state.pos, offset == 0);
    if (offset) {
        pi_copy(again, offset, bytes);
        unsigned differ = 0, first = 0, last = 0;
        for (unsigned i = 0; i < bytes / 4; i++)
            if (((uint32_t *)again)[i] != ((const uint32_t *)data)[i]) { if (!differ++) first = i; last = i; }
        say("TBHD,AGAIN,same_as_first=%d,words_differ=%u,first=%u,last=%u\n",
            sum_words(again, bytes) == first_sum[block], differ, first, last);
        for (unsigned i = first; differ && i <= last && i < first + 12; i++)
            say("TBHD,WORD,%u,bad=%08lx,again=%08lx\n", i, (unsigned long)((const uint32_t *)data)[i],
                (unsigned long)((uint32_t *)again)[i]);
    }
    hd_die("block_changed", block);
}
#endif

#ifdef HD_STREAM
#include "console_stream.h"
#else
static void stream_pause(void) {}
#endif

/* The first `bytes` of a block, in RDRAM or read into `into`. */
static const uint8_t *fetch(unsigned block, size_t bytes, uint8_t *into)
{
    if (in_ram[block]) return in_ram[block];
    stream_pause();
    const uint32_t sectors = (bytes + 511) / 512;
    uint32_t offset = cached[block];
    if (!offset) {
        const uint32_t t0 = TICKS_READ();
        list_read(where[block], sectors, LANDING);
        cost[in_output].card += (uint32_t)(TICKS_READ() - t0);
        card_sectors += sectors;
        offset = LANDING;
    }
    const uint32_t t1 = TICKS_READ();
    pi_copy(into, offset, sectors * 512);
    cost[in_output].pi += (uint32_t)(TICKS_READ() - t1);
    return into;
}

const void *hd_need(unsigned block, size_t bytes)
{
    if (block == HD_B_NORM) { in_output = 1; output_start = TICKS_READ(); }
    if (block >= HD_BLOCKS || bytes > size[block] || bytes > BLOCK_MAX) hd_die("block", block);
    if (block == HD_B_NGIDX) return index_buffer;
#ifdef HD_STREAM
    if (xfers && xfer_of[block] != NO_XFER) {
        const uint32_t before = stream_wait_ticks;
        const uint8_t *streamed = stream_need(block);
        cost[0].pi += stream_wait_ticks - before;
#ifdef HD_CHECK
        check_block(block, streamed, 0, (bytes + 511) / 512 * 512);
#endif
        return streamed;
    }
#endif
    const uint8_t *data = fetch(block, bytes, block_buffer);
#ifdef HD_CHECK
    check_block(block, data, data == block_buffer ? cached[block] ? cached[block] : LANDING : 0,
                (bytes + 511) / 512 * 512);
#endif
    return data;
}

#ifdef HD_BESIDE
/* A block of the transfer in use: asking for it again moves nothing on. */
static bool hd_block_held(unsigned block)
{
#ifdef HD_STREAM
    return xfers && xfer_of[block] != NO_XFER && xfer_of[block] == use_at;
#else
    (void)block;
    return false;
#endif
}
#endif

#ifdef HD_TOP2
#include "top_console.h"
#endif

static void load_table(void)
{
    card_to_cart(0, 1, LANDING);
    pi_copy(block_buffer, LANDING, 512);
    const uint32_t count = *(uint32_t *)(block_buffer + 4);
    /* A file with the first-pass blocks also serves the plain scan. */
    if (memcmp(block_buffer, "HDF1", 4) || (count != HD_TOP_BLOCKS && (count != HD_BLOCKS || USE_TOP)))
        hd_die("header", count);
#ifdef HD_TOP2
    if (USE_TOP) {
        if (memcmp(block_buffer + 8, "COLS", 4)) hd_die("columns", 0);
        memcpy(top_column, block_buffer + 12, sizeof top_column);
        memcpy(top_factor, block_buffer + 12 + sizeof top_column, sizeof top_factor);
    }
#endif
    for (unsigned i = 0; i < count; i += 1024) {
        const unsigned n = count - i < 1024 ? count - i : 1024;
        card_to_cart(1 + i / 16, (n + 15) / 16, LANDING);
        pi_copy(block_buffer, LANDING, (n + 15) / 16 * 512);
        for (unsigned j = 0; j < n; j++) {
            const uint32_t *entry = (const uint32_t *)(block_buffer + 32 * j);
            where[i + j] = entry[5];
            size[i + j] = entry[6];
        }
    }
}

static uint32_t used, run_sector, run_count, run_offset, left_blocks;
static uint64_t left_bytes;
static uint32_t ram_blocks, ram_bytes;

static void flush_run(void)
{
    if (run_count) card_to_cart(run_sector, run_count, run_offset);
    run_count = 0;
}

static void keep(unsigned block)
{
    const uint32_t sectors = (size[block] + 511) / 512;
    if (!sectors || cached[block]) return;
    if (CACHE + (used + sectors) * 512 > CACHE_END) {
        left_blocks++;
        left_bytes += size[block];
        return;
    }
    cached[block] = CACHE + used * 512;
    if (run_count && run_sector + run_count != where[block]) flush_run();
    if (!run_count) { run_sector = where[block]; run_offset = cached[block]; }
    run_count += sectors;
    used += sectors;
}

/* Fill free RDRAM with blocks that would otherwise come from the card every token. */
static void fill_ram(unsigned first, unsigned end)
{
    for (unsigned b = first; b < end; b++) {
        const uint32_t bytes = (size[b] + 511) / 512 * 512;
        heap_stats_t heap;
        sys_get_heap_stats(&heap);
        if (!bytes || cached[b] || (uint32_t)(heap.total - heap.used) < bytes + RAM_SPARE) continue;
        uint8_t *ram = memalign(16, bytes);
        if (!ram) return;
        card_to_cart(where[b], bytes / 512, LANDING);
        pi_copy(ram, LANDING, bytes);
        in_ram[b] = ram;
        ram_blocks++;
        ram_bytes += bytes;
    }
}

/* One token; notes its time and where it went. */
#ifdef HD_PCPROF
/* A measurement build: where the CPU is while the RSP stands still. A timer takes the interrupted
 * address every 199 us of the prompt; tools symbolise the printed buckets of 32 bytes. */
enum { PC_BUCKETS = 16384 };
static uint16_t pc_idle[PC_BUCKETS], pc_pending[PC_BUCKETS];   /* pending: a job was ready to start */
static uint32_t pc_samples, pc_stopped;
static void pc_sample(int overflow)
{
    uint32_t pc;
    __asm__ volatile("mfc0 %0, $14" : "=r"(pc));
    pc_samples++;
    if (!(*SP_STATUS & SP_STATUS_HALTED) || (*SP_STATUS & (SP_STATUS_DMA_BUSY | SP_STATUS_IO_BUSY))) return;
    pc_stopped++;
    pc_idle[(pc - 0x80000000u) / 32 % PC_BUCKETS]++;
    if (jobs_started < jobs_posted) pc_pending[(pc - 0x80000000u) / 32 % PC_BUCKETS]++;
}
#endif

/* One answer token, or the whole prompt (n tokens). */
static int step(const char *kind, int index, const int *tokens, int n, bool output)
{
    memset(cost, 0, sizeof cost);
    rsp_wait_ticks = 0;
#ifdef HD_PROF
    memset(prof, 0, sizeof prof);
    memset(prof_wait, 0, sizeof prof_wait);
#ifdef HD_RSPSOLO
    memset(solo_ticks, 0, sizeof solo_ticks);
#endif
    prof_at = TICKS_READ();
#endif
    in_output = 0;
    card_sectors = 0;
#ifdef HD_STREAM
    stream_output = output;
#endif
#ifdef HD_PCPROF
    timer_link_t *sampler = NULL;
    if (n > 1) { timer_init(); sampler = new_timer(TICKS_FROM_US(199), TF_CONTINUOUS, pc_sample); }
#endif
    const uint64_t t0 = get_ticks();
#ifdef HD_STREAM
    const int next = n == 1 ? hd_step(&state, *tokens, output ? NULL : HD_NO_OUTPUT)
                            : hd_prompt(&state, tokens, n, ring + PROMPT_SLOTS * HD_SLOT_BYTES,
                                        (HD_SLOTS - PROMPT_SLOTS) * HD_SLOT_BYTES / hd_token_bytes(), output);
#else
    const int next = hd_step(&state, *tokens, output ? NULL : HD_NO_OUTPUT);
#endif
    const uint32_t out_ticks = output ? TICKS_READ() - output_start : 0;
    const uint64_t total = get_ticks() - t0;
#ifdef HD_PCPROF
    if (sampler) {
        delete_timer(sampler);
        say("TBHD,PCSUM,samples=%lu,idle=%lu\n", (unsigned long)pc_samples, (unsigned long)pc_stopped);
        for (int i = 0; i < PC_BUCKETS; i++)
            if (pc_idle[i]) say("TBHD,PC,%08lx,%u\n", (unsigned long)(0x80000000u + 32u * i), pc_idle[i]);
        for (int i = 0; i < PC_BUCKETS; i++)
            if (pc_pending[i]) say("TBHD,PCP,%08lx,%u\n", (unsigned long)(0x80000000u + 32u * i), pc_pending[i]);
    }
#endif
    if (next < 0) hd_die("hd_step", index);
    cost[0].rsp = rsp_wait_ticks;    /* the CPU's waits, not the RSP's work */
    const uint64_t whole[2] = {total - out_ticks, out_ticks};
    say("TBHD,%s,%d,in=%d,next=%d,total_ms=%llu,card_sectors=%lu", kind, index, tokens[n - 1], next,
           (unsigned long long)(total / (TICKS_PER_SECOND / 1000)), (unsigned long)card_sectors);
    for (int b = 0; b < 2; b++) {
        const uint64_t cpu = whole[b] - cost[b].pi - cost[b].card - cost[b].rsp;
        say(",%s:pi=%llu/card=%llu/rsp=%llu/cpu=%llu", b ? "output" : "body",
               (unsigned long long)(cost[b].pi / (TICKS_PER_SECOND / 1000)),
               (unsigned long long)(cost[b].card / (TICKS_PER_SECOND / 1000)),
               (unsigned long long)(cost[b].rsp / (TICKS_PER_SECOND / 1000)),
               (unsigned long long)(cpu / (TICKS_PER_SECOND / 1000)));
    }
    say("\n");
#ifdef HD_PROF
    static const char *const names[] = {"norm", "prepare", "gates", "q", "k", "scores", "v", "o", "act", "up", "down", "convert"};
    if (index == 1 || n > 1) {
        say("TBHD,PROF_US,%s", kind);
        for (int i = 0; i < PROF_N; i++) say(",%s=%lu", names[i], (unsigned long)(prof[i] / (TICKS_PER_SECOND / 1000000)));
        say("\n");
        say("TBHD,WAIT_US,%s", kind);
        for (int i = 0; i < PROF_N; i++) say(",%s=%lu", names[i], (unsigned long)(prof_wait[i] / (TICKS_PER_SECOND / 1000000)));
        say("\n");
#ifdef HD_RSPSOLO
        say("TBHD,SOLO_MS,%s,bands=%lu,attention=%lu\n", kind, (unsigned long)(solo_ticks[0] / (TICKS_PER_SECOND / 1000)),
            (unsigned long)(solo_ticks[1] / (TICKS_PER_SECOND / 1000)));
#endif
    }
#endif
    return next;
}

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("haidass", "tbhd1");
    debug_init_usblog();
    if (!sc64aux_ready()) {
        debugf("TBHD,NO_CART\n");
        for (;;) { sc64aux_poll(); wait_ms(1); }
    }
    t64_status_update(&(t64_status_data){.phase = "Haidass"});
    wait_start();
    if (v8_image_c_begin(&card)) hd_die("begin", card.failure);
    v8c_poke(&card, RECORDER, 0x00004f47u);
    load_table();
    if (size[HD_B_NGIDX] > sizeof index_buffer) hd_die("index", size[HD_B_NGIDX]);
    const uint32_t index_sectors = (size[HD_B_NGIDX] + 511) / 512;
    card_to_cart(where[HD_B_NGIDX], index_sectors, LANDING);
    pi_copy(index_buffer, LANDING, index_sectors * 512);
    cached[HD_B_NGIDX] = LANDING;

    const uint64_t load0 = get_ticks();
    keep(HD_B_NORM);               /* read every token and tiny */
    keep(HD_B_PROJ8);
#ifdef HD_STREAM
    ahead_base = CACHE + used * 512;
    used += AHEAD * AHEAD_SECTORS;
    for (unsigned b = HD_B_LAYER; b < HD_BLOCKS; b++)
        if (!left_on_card(b)) keep(b);
#else
    for (unsigned b = HD_B_LAYER; b < HD_BLOCKS; b++) keep(b);
#endif
    const unsigned body_left = left_blocks;
    const uint64_t body_left_bytes = left_bytes;
    if (USE_TOP)
        for (unsigned b = HD_B_TOP; b < HD_TOP_BLOCKS; b++) keep(b);
    for (unsigned c = 0; c < HD_EMB_CHUNKS; c++) keep(HD_B_EMB8 + c);
    flush_run();
    hd_init(&state, HD_ALL8 | (USE_TOP ? HD_TOP : 0));
#ifdef HD_TOP2
    top_load_scales();
#endif
#ifdef HD_STREAM
    ring = memalign(16, HD_SLOTS * HD_SLOT_BYTES);
    if (!ring) hd_die("ring", HD_SLOTS * HD_SLOT_BYTES);
#endif
#ifdef HD_LAYOUT
    for (unsigned b = HD_B_LAYER; b < HD_BLOCKS; b++)
        if (hd_home[b - HD_B_LAYER] == 2) fill_ram(b, b + 1);
#endif
    if (USE_TOP) fill_ram(HD_B_TOP, HD_TOP_BLOCKS);
    fill_ram(HD_B_LAYER, HD_BLOCKS);
    fill_ram(HD_B_EMB8, HD_B_EMB8 + HD_EMB_CHUNKS);
#ifdef HD_STREAM
    stream_plan();
#endif
    /* The cache covers the words finish() guards; record their loaded values. */
    card.guard[0] = v8c_peek(&card, V8C_CART - 4);
    card.guard[1] = v8c_peek(&card, V8C_CART + V8C_MAX * 512);
    say("TBHD,LOAD,ms=%llu,cached_bytes=%lu,body_blocks_on_card=%u,body_bytes_on_card=%llu,"
           "output_blocks_on_card=%lu\n",
           (unsigned long long)((get_ticks() - load0) / (TICKS_PER_SECOND / 1000)),
           (unsigned long)used * 512, body_left, (unsigned long long)body_left_bytes,
           (unsigned long)(left_blocks - body_left));

    v8c_poke(&card, V8C_MODE, 0x53430006u);
    if ((v8c_peek(&card, V8C_MODE) >> 16) != 0x5b06) hd_die("mode", 0);
    fast_since = v8c_clock();
    v8c_poke(&card, V8C_LIST, 0x5353);
    list_on = true;
    if (v8c_peek(&card, V8C_LIST) != 0x80000000u) hd_die("list_open", 0);

    heap_stats_t heap;
    sys_get_heap_stats(&heap);
    say("TBHD,RAM,rdram=%d,free=%d,state=%u,scratch=%u,blocks=%lu,block_bytes=%lu\n", get_memory_size(),
           heap.total - heap.used, (unsigned)sizeof state, (unsigned)hd_scratch_bytes(),
           (unsigned long)ram_blocks, (unsigned long)ram_bytes);

    int next = -1;
#ifdef HD_STREAM
    next = step("P", PROMPT - 1, prompt, PROMPT, true);
#else
    for (int i = 0; i < PROMPT; i++) next = step("P", i, prompt + i, 1, i == PROMPT - 1);
#endif
    int answer[ANSWER], count = 0;
    while (count < ANSWER) {
        answer[count++] = next;
        if (next == 0 || next == 36801 || next == 36802 || count == ANSWER) break;
        next = step("A", count, &next, 1, true);
    }

    stream_pause();
    v8c_poke(&card, V8C_LIST, 0);
    wait_ms(5);
    v8c_poke(&card, V8C_MODE, 0x53430000u);
    if ((v8c_peek(&card, V8C_MODE) >> 16) != 0x5b00) hd_die("mode_off", 0);
    list_on = false;
    v8c_poke(&card, RECORDER, 0);
#ifdef HD_TOPCHECK
    say("TBHD,TOPCHECK,packets=%lu,differ=%lu\n", (unsigned long)top_compared, (unsigned long)top_differ);
#endif
#ifdef HD_TOPVERIFY
    say("TBHD,TOPVERIFY,outputs=%lu,misses=%lu\n", (unsigned long)top_checks, (unsigned long)top_misses);
#endif
    const int rc = v8_image_c_finish(&card);
#ifdef HD_STREAM
    say("TBHD,STREAM,transfers=%u,landed=%lu,waits=%lu,wait_ms=%lu,from_card=%u,holds=%lu\n", xfers, (unsigned long)landed,
        (unsigned long)stream_waits, (unsigned long)(stream_wait_ticks / (TICKS_PER_SECOND / 1000)), card_xfers,
        (unsigned long)stream_holds);
#ifdef HD_QUICK
    say("TBHD,QUICK,starts=%lu\n", (unsigned long)quick_starts);
#endif
#endif
    say("TBHD,END,finish=%d,failure=%lu,ids=", rc, (unsigned long)card.failure);
    for (int i = 0; i < count; i++) say("%d%s", answer[i], i + 1 < count ? "," : "\n");
    print_notes();                 /* one packet per line: the USB log pads packets with zeros */
    for (;;) { sc64aux_poll(); wait_ms(1); }
}
