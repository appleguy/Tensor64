/* Body weights streamed ahead of the model. The model reads its body blocks in the
 * same order every token, so transfers form one endless loop: each finished bus
 * transfer raises an interrupt that posts the next one while a slot is free.
 * Included by console_model_guest.c after its card and cache tables.
 *
 * While the stream runs, the bus stays at PWD0 and nothing else may touch the
 * cartridge: call stream_pause() first (card reads, register reads, printing). */

#ifndef HD_SLOTS
#define HD_SLOTS 20u
#endif
#ifndef HD_SLOT_BYTES
#define HD_SLOT_BYTES 42624u           /* two blocks of 21,312 B or 18,944 B */
#endif
#define NO_XFER 0xffffu

static struct { uint32_t offset, bytes; } xfer[HD_BLOCKS - HD_B_LAYER];
static uint16_t xfer_of[HD_BLOCKS];
static unsigned xfers;
static uint8_t *ring;
static volatile uint32_t posted, landed, stream_fault;
static volatile bool stream_busy, stream_run;
static uint32_t current;               /* sequence number of the transfer in use; older slots are free */
static uint32_t stream_waits, stream_wait_ticks;

/* Interrupts off, or inside the handler. */
static void stream_post(void)
{
    if (!stream_run || stream_busy || posted - current >= HD_SLOTS) return;
    const unsigned t = posted % xfers;
    uint8_t *slot = ring + posted % HD_SLOTS * HD_SLOT_BYTES;
    data_cache_writeback_invalidate_all();     /* 8 KB cache: cheaper than walking 42 KB */
    stream_busy = true;
    posted++;
    dma_read_raw_async(slot, CART_BASE + xfer[t].offset, xfer[t].bytes);
}

static void stream_done(void)
{
    if (!stream_busy) return;
    if (*PI_STATUS & 4u) stream_fault = 1;
    if (*PI_STATUS & 3u) return;               /* not ours, or still moving */
    stream_busy = false;
    landed++;
    stream_post();
}

static void stream_resume(void)
{
    if (!xfers || stream_run) return;
    v8c_idle(&card);
    v8c_tune(V8C_PWD0);
    *PI_STATUS = 2;
    MEMORY_BARRIER();
    disable_interrupts();
    stream_run = true;
    set_PI_interrupt(1);
    stream_post();
    enable_interrupts();
}

static void stream_pause(void)
{
    if (!stream_run) return;
    stream_run = false;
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

/* Group neighbouring cartridge blocks into transfers; blocks kept in RDRAM are skipped. */
static void stream_plan(void)
{
    memset(xfer_of, 0xff, sizeof xfer_of);
    for (unsigned b = HD_B_LAYER; b < HD_BLOCKS; b++) {
        const uint32_t bytes = (size[b] + 511) / 512 * 512;
        if (!bytes || in_ram[b]) continue;
        if (!cached[b]) hd_die("not_cached", b);
        if (bytes > HD_SLOT_BYTES) hd_die("slot", b);
        if (!xfers || xfer[xfers - 1].offset + xfer[xfers - 1].bytes != cached[b] ||
            xfer[xfers - 1].bytes + bytes > HD_SLOT_BYTES) {
            xfer[xfers].offset = cached[b];
            xfer[xfers++].bytes = 0;
        }
        xfer[xfers - 1].bytes += bytes;
        xfer_of[b] = xfers - 1;
    }
    if (xfers <= HD_SLOTS) hd_die("few_transfers", xfers);
    register_PI_handler(stream_done);
}

/* The block's bytes, waiting for them if needed. Valid until the next call. */
static const void *stream_need(unsigned block)
{
    const unsigned t = xfer_of[block];
    if (t != current % xfers) {
        disable_interrupts();
        current++;
        stream_post();
        enable_interrupts();
        if (t != current % xfers) hd_die("order", block);
    }
    if (!stream_run) stream_resume();
    if ((int32_t)(landed - current) <= 0) {
        const uint32_t start = v8c_clock();
        while ((int32_t)(landed - current) <= 0)
            if (stream_fault || v8c_clock() - start > TICKS_FROM_MS(500)) hd_die("stream", block);
        stream_waits++;
        stream_wait_ticks += v8c_clock() - start;
    }
    return ring + current % HD_SLOTS * HD_SLOT_BYTES + (cached[block] - xfer[t].offset);
}

/* t64-gateware (Claude Opus 5.6), session f146a6ae-666e-4c2f-916f-4e250e36756a */
