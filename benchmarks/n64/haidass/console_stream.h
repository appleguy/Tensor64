/* Body weights streamed ahead of the model. The model reads its body blocks in the
 * same order every token, so transfers form one endless loop: each finished bus
 * transfer raises an interrupt that posts the next one while a slot is free.
 * Included by console_model_guest.c after its card and cache tables.
 *
 * Blocks left on the card (left_on_card) are read ahead into a few cartridge
 * slots while the bus carries other blocks, then streamed like the rest.
 *
 * The CPU must not leave slot data in its cache: only the RSP reads bands. The one
 * block a layer that the CPU reads goes to a buffer of its own, one for even and
 * one for odd layers, valid until stream_forget() late in that layer. Flushing
 * in the handler instead cost 85 us of idle bus at each of 1,800 transfers.
 *
 * While the stream runs, the bus stays at PWD0 and nothing else may touch the
 * cartridge: call stream_pause() first (card reads, register reads, printing). */

/* HD_LAYOUT: transfer size, ring and homes from the planner; HEADER_DIR holds it. */
#ifdef HD_LAYOUT
#include "hd_layout.h"
#endif
#ifndef HD_SLOTS
#define HD_SLOTS 20u
#endif
#ifndef HD_SLOT_BYTES
#define HD_SLOT_BYTES 43008u           /* a first-pass block; or two of 21,312 B or 18,944 B */
#endif
#define NO_XFER 0xffffu
#define PROMPT_SLOTS 4u                /* while the prompt's tokens use the rest of the ring */

#define AHEAD 4u                       /* cartridge slots for blocks coming from the card */
#ifndef AHEAD_SECTORS
#define AHEAD_SECTORS 74u              /* two blocks of 18,944 B */
#endif

enum { MAX_XFERS = HD_BLOCKS - HD_B_LAYER + HD_TOP_BLOCKS - HD_B_TOP };
static struct { uint32_t offset, bytes, sector; uint8_t *own; } xfer[MAX_XFERS];
#define SMALL_BYTES 11776u
static _Alignas(16) uint8_t small_buffer[2][SMALL_BYTES];   /* offset 0: from the card */
static uint16_t xfer_of[HD_TOP_BLOCKS], card_xfer[HD_BLOCKS - HD_B_LAYER];
static uint8_t inner[HD_TOP_BLOCKS];       /* sectors from the transfer's start */
static uint32_t ahead_base;
static unsigned card_xfers;
static uint32_t card_sent;             /* card transfers started on the bus */
static uint32_t card_asked;            /* card transfers queued at the card */
static uint32_t ahead_job[AHEAD];
static uint32_t stream_holds;
static bool sending_card;
static unsigned xfers, body_xfers;     /* the body's come first, then the output layer's packets */
static volatile bool stream_output;    /* does the current token run the output layer? */
static unsigned post_at, use_at, use_next;   /* next transfer to post, transfer in use, the one after it */

/* Extra rows for the output layer, read from the card between transfers. */
#define ROW_CAP 256u
static uint32_t row_sector[ROW_CAP];
static volatile uint32_t rows_wanted, rows_asked;
static uint32_t row_last_job;
static volatile bool rows_here;        /* every row asked for has landed */
static uint8_t *ring;
static volatile uint32_t posted, landed, stream_fault;
static volatile unsigned slots_open = PROMPT_SLOTS, slots_wanted = PROMPT_SLOTS;
static unsigned slot_next;
static uint8_t slot_of[32];            /* by sequence number */
static volatile bool stream_busy, stream_run;
static uint32_t current;               /* sequence number of the transfer in use; older slots are free */
static uint32_t stream_waits, stream_wait_ticks;

#ifdef HD_QUICK
#include "stream_quick.h"
#endif

/* Queue the next card transfer's read. The bus must be idle. */
static void ahead_ask(void)
{
    const unsigned t = card_xfer[card_asked % card_xfers], n = xfer[t].bytes / 512;
    v8c_tune(V8C_BOOT);
    if (v8c_clock() - fast_since > TICKS_FROM_MS(4000)) {    /* it expires after 10.7 s */
        if ((v8c_peek(&card, V8C_MODE) >> 16) != 0x5b06) stream_fault = 3;
        v8c_poke(&card, V8C_MODE, 0x53430006u);
        fast_since = v8c_clock();
    }
    ahead_job[card_asked % AHEAD] = tail;
    job_queue(xfer[t].sector, n, ahead_base + card_asked % AHEAD * AHEAD_SECTORS * 512);
    v8c_poke(&card, V8L_TAIL_REG, tail & 63);
    v8c_tune(V8C_PWD0);
    card_asked++;
    card_sectors += n;
}

/* Has the next card transfer's read finished? The bus must be idle. */
static bool ahead_ready(void)
{
    if (card_sent == card_asked) return false;
    const uint32_t job = ahead_job[card_sent % AHEAD];
    if ((int32_t)(jobs_seen - job) > 1) return true;    /* a later job has started */
    v8c_tune(V8C_BOOT);
    const uint32_t done = jobs_finished();
    v8c_tune(V8C_PWD0);
    return (int32_t)(done - job) > 0;
}

/* Queue a few wanted rows, or see whether the last ones landed. The bus must be idle. */
static void rows_step(void)
{
    if (rows_here) return;
    v8c_tune(V8C_BOOT);
    const uint32_t done = jobs_finished();
    unsigned n = 0;
    while (n < 6 && rows_asked != rows_wanted && tail - done < 56) {
        row_last_job = tail;
        job_queue(row_sector[rows_asked], 1, LANDING + rows_asked * 512);
        rows_asked++;
        n++;
    }
    if (n) {
        v8c_poke(&card, V8L_TAIL_REG, tail & 63);
        card_sectors += n;
    } else if (rows_asked == rows_wanted && (int32_t)(done - row_last_job) > 0) {
        rows_here = true;
    }
    v8c_tune(V8C_PWD0);
}

/* From the CPU: the handler does it while transfers follow each other. */
static void rows_kick(void)
{
    disable_interrupts();
    if (stream_run && !stream_busy) rows_step();
    enable_interrupts();
}

#ifdef HD_LAYOUT
/* Before a prompt pass. Posting is only a few slots ahead, so the end of the last pass sees it. */
static void stream_pass(bool output) { stream_output = output; }
#endif

static unsigned xfer_after(unsigned t)
{
    t++;
    return t == xfers || (t == body_xfers && !stream_output) ? 0 : t;
}

#ifdef HD_QUICK
/* While a transfer moves: set up the next one for the interrupt's entry, if its
 * completion needs nothing else from the bus. Interrupts off, or in the handler. */
static void stream_arm(void)
{
#ifndef HD_CHECK
    quick.len = 0;
    if (!stream_run || !stream_busy || sending_card || !rows_here || posted - current >= slots_open) return;
    const unsigned t = post_at;
    if (!xfer[t].offset) return;
    unsigned next = slot_next, open = slots_open;
    if (next == open) {
        if (open != slots_wanted) open = slots_wanted;
        else next = 0;
    }
    uint8_t *slot = xfer[t].own ? xfer[t].own : ring + next * HD_SLOT_BYTES;
    quick.slot = next;
    quick.slot_next = next + 1;
    quick.slots_open = open;
    quick.ram = PhysicalAddr(slot);
    quick.cart = CART_BASE + xfer[t].offset;
    quick.started = 0;
    MEMORY_BARRIER();
    quick.len = xfer[t].bytes - 1;
#endif
}
#else
#define stream_arm() ((void)0)
#endif

/* Interrupts off, or inside the handler. */
static void stream_post(void)
{
    if (stream_busy) stream_arm();             /* a slot may have come free */
    if (!stream_run || stream_busy || posted - current >= slots_open) return;
    const unsigned t = post_at;
    uint32_t offset = xfer[t].offset;
    sending_card = !offset;
    if (sending_card) {
        if (!ahead_ready()) { stream_holds++; return; }   /* asked again by stream_need */
        offset = ahead_base + card_sent++ % AHEAD * AHEAD_SECTORS * 512;
    }
    if (slot_next == slots_open) {             /* the ring grows only where it wraps */
        if (slots_open != slots_wanted) slots_open = slots_wanted;
        else slot_next = 0;
    }
    slot_of[posted % 32] = slot_next;
    uint8_t *slot = xfer[t].own ? xfer[t].own : ring + slot_next * HD_SLOT_BYTES;
    slot_next++;
#ifdef HD_CHECK
    data_cache_writeback_invalidate_all();     /* the check reads every block */
#endif
    stream_busy = true;
    posted++;
    post_at = xfer_after(t);
    dma_read_raw_async(slot, CART_BASE + offset, xfer[t].bytes);
    stream_arm();
}

static void stream_done(void)
{
    if (!stream_busy) return;
#ifdef HD_QUICK
    if (quick.started) {               /* the entry has the next one moving already */
        quick.started = 0;
        quick_starts++;
        landed++;
        slot_of[posted % 32] = quick.slot;
        slot_next = quick.slot_next;
        slots_open = quick.slots_open;
        posted++;
        post_at = xfer_after(post_at);
        sending_card = false;          /* stream_busy stays */
        stream_arm();
        return;
    }
    quick.len = 0;
#endif
    if (*PI_STATUS & 4u) stream_fault = 1;
    if (*PI_STATUS & 3u) return;               /* not ours, or still moving */
    stream_busy = false;
    landed++;
    if (sending_card) ahead_ask();             /* its cartridge slot is free again */
    rows_step();
    stream_post();
}

static void stream_resume(void)
{
    if (!xfers || stream_run) return;
    if (!posted) data_cache_writeback_invalidate_all();
    v8c_idle(&card);
    v8c_tune(V8C_PWD0);
    *PI_STATUS = 2;
    MEMORY_BARRIER();
    disable_interrupts();
    stream_run = true;
    while (card_xfers && card_asked < AHEAD) ahead_ask();
    set_PI_interrupt(1);
    stream_post();
    enable_interrupts();
}

static void stream_pause(void)
{
    if (!stream_run) return;
    disable_interrupts();
    stream_run = false;
#ifdef HD_QUICK
    quick.len = 0;
#endif
    enable_interrupts();
    const uint32_t start = v8c_clock();
    while (stream_busy)
        if (v8c_clock() - start > TICKS_FROM_MS(250)) { stream_fault = 2; break; }
    set_PI_interrupt(0);
    v8c_idle(&card);
    *PI_STATUS = 2;
    MEMORY_BARRIER();
    v8c_idle(&card);
    v8c_tune(V8C_BOOT);
}

/* Five evenly spaced pairs of blocks a layer stay on the card, which leaves
 * cartridge memory for the output layer's first pass. */
static bool left_on_card(unsigned block)
{
#ifdef HD_LAYOUT
    return hd_home[block - HD_B_LAYER] != 0;
#endif
    static const uint8_t pair[] = {HD_L_QKV + 6, HD_L_O + 4, HD_L_GATE + 20, HD_L_GATE + 44, HD_L_DOWN + 12};
    const unsigned at = (block - HD_B_LAYER) % HD_L_COUNT;
    for (unsigned i = 0; i < sizeof pair; i++)
        if (at == pair[i] || at == pair[i] + 1u) return true;
    return false;
}

/* Group neighbouring cartridge blocks into transfers; blocks kept in RDRAM are skipped. */
static void stream_plan(void)
{
    memset(xfer_of, 0xff, sizeof xfer_of);
    for (unsigned b = HD_B_LAYER; b < HD_BLOCKS; b++) {
        const uint32_t bytes = (size[b] + 511) / 512 * 512;
        if (!bytes || in_ram[b]) continue;
        if (bytes > (cached[b] ? HD_SLOT_BYTES : AHEAD_SECTORS * 512)) hd_die("slot", b);
        const bool small = (b - HD_B_LAYER) % HD_L_COUNT == HD_L_SMALL;
        if (small && bytes > SMALL_BYTES) hd_die("small", b);
        const bool joins = !small && xfers && !xfer[xfers - 1].own && xfer[xfers - 1].bytes + bytes <= HD_SLOT_BYTES &&
            (cached[b] ? xfer[xfers - 1].offset && xfer[xfers - 1].offset + xfer[xfers - 1].bytes == cached[b]
                       : !xfer[xfers - 1].offset && xfer[xfers - 1].sector + xfer[xfers - 1].bytes / 512 == where[b] &&
                         xfer[xfers - 1].bytes + bytes <= AHEAD_SECTORS * 512);
        if (!joins) {
            if (!cached[b]) card_xfer[card_xfers++] = xfers;
            xfer[xfers].offset = cached[b];
            xfer[xfers].sector = where[b];
            xfer[xfers].own = small ? small_buffer[(b - HD_B_LAYER) / HD_L_COUNT & 1] : NULL;
            xfer[xfers++].bytes = 0;
        }
        inner[b] = xfer[xfers - 1].bytes / 512;
        xfer[xfers - 1].bytes += bytes;
        xfer_of[b] = xfers - 1;
    }
    body_xfers = xfers;
    for (unsigned b = HD_B_TOP; USE_TOP && b < HD_TOP_BLOCKS; b++) {
        if (in_ram[b]) continue;
        if (!cached[b] || size[b] > HD_SLOT_BYTES) hd_die("top_slot", b);
        xfer[xfers].offset = cached[b];
        xfer[xfers].bytes = (size[b] + 511) / 512 * 512;
        xfer_of[b] = xfers++;
    }
    rows_here = true;
    use_next = 1;
    if (body_xfers <= HD_SLOTS || (card_xfers && card_xfers <= AHEAD)) hd_die("few_transfers", xfers);
    register_PI_handler(stream_done);
#ifdef HD_QUICK
    quick_open();
#endif
}

/* The block's bytes, waiting for them if needed. Valid until the next call. */
static const void *stream_need(unsigned block)
{
    const unsigned t = xfer_of[block];
    if (t != use_at) {
        if (t != use_next) hd_die("order", block);
        use_at = t;
        use_next = xfer_after(t);              /* now: stream_output changes with the token */
        disable_interrupts();
        current++;
        stream_post();
        enable_interrupts();
    }
    if (!stream_run) stream_resume();
    if ((int32_t)(landed - current) <= 0) {
        const uint32_t start = v8c_clock();
        while ((int32_t)(landed - current) <= 0)
        {
            if (stream_fault || v8c_clock() - start > TICKS_FROM_MS(500)) hd_die("stream", block);
            if (stream_busy) continue;
            disable_interrupts();
            stream_post();                     /* it may be held for the card */
            enable_interrupts();
        }
        stream_waits++;
        stream_wait_ticks += v8c_clock() - start;
    }
    if (xfer[t].own) return xfer[t].own;
    return ring + slot_of[current % 32] * HD_SLOT_BYTES + inner[block] * 512u;
}

/* The CPU is done with a layer's own buffer: 8 KB of cache is quicker to clear than 39 KB is to walk. */
static void stream_forget(const void *data, size_t bytes)
{
    (void)bytes;
    if (data == small_buffer[0] || data == small_buffer[1]) data_cache_writeback_invalidate_all();
}

/* The prompt's tokens are done with their part of the ring. */
void hd_work_free(void)
{
    data_cache_writeback_invalidate_all();     /* none of their data may be written back over a slot */
    slots_wanted = HD_SLOTS;
}

/* t64-gateware (Claude Opus 5.6), session f146a6ae-666e-4c2f-916f-4e250e36756a */
