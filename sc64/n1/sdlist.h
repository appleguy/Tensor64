/* sdlist.h: single-sector card records read into cart SDRAM while the PI streams the ROM. Gateware image C (fpga-20261221/REPORT-20261222.md);
 * on any other image sl_open() returns 0 and the caller keeps its firmware path. Queue early, collect later: up to 63 reads may be outstanding.
 * The includer provides pi_idle, pi_boot, io_w, io_r, sc64_unlock and REG as in n1_rsp.h. Rules:
 *  - every call: interrupts off and no PI transfer running (sl_queue/sl_poll/sl_take leave boot PI timing);
 *  - no SD command to the cart firmware (no FatFs, no 'I'/'s') while reads are outstanding: collect them or sl_close(), then wait for sl_idle();
 *  - ROM reads while reads are outstanding use clean-first-word arming (mode 6 or 14), which the caller sets;
 *  - while armed with 6 or 14 the cart ignores PI writes to ROM space, the libdragon USB log included: disarm before logging. */
#define SL_CTL 0x1FFF0050u
#define SL_TAIL 0x1FFF0054u
#define SL_RING 0x1FFF0800u
#define SL_SLOTS 64u
#define SL_MAX 63u
static struct { uint32_t at, put, sent, done; int on; } sl;               /* at: SDRAM offset of 64 * 512 B above the ROM; put/done count reads since sl_open */
static uint32_t sl_ring[4 * SL_SLOTS] __attribute__((aligned(16)));

static int sl_idle(void) { pi_boot(); return !(io_r(SL_CTL) >> 15 & 1); }
/* also cancels a running list (the read in flight is aborted). Do not use the card for another 5 ms after cancelling */
static void sl_close(void) { pi_boot(); sc64_unlock(); io_w(SL_CTL, 0); sl.on = 0; sl.done = sl.sent = sl.put; }
static int sl_open(uint32_t at) {
    data_cache_hit_writeback_invalidate(sl_ring, sizeof sl_ring);    /* written uncached from here on */
    sl_close(); for (uint32_t t = TICKS_READ(); !sl_idle();) if (TICKS_READ() - t > 46875u * 200) return 0;
    io_w(SL_CTL, 0x5353);                                             /* on, shared SDRAM writes; head and tail restart at 0 */
    uint32_t s = io_r(SL_CTL); sl.at = at; sl.put = sl.sent = sl.done = 0;
    return sl.on = (s >> 31) && s != 0xFFFFFFFFu;
}
static int sl_free(void) { return (int)(SL_MAX - (sl.put - sl.done)); }
/* one job: `sectors` (1..16) card sectors from lba into SDRAM offset `to`. Needs sl_free(); nothing starts before sl_kick() */
static void sl_add(uint32_t to, uint32_t sectors, uint32_t lba) {
    uint32_t *r = (uint32_t *)UncachedAddr(sl_ring) + 4 * (sl.put++ % SL_SLOTS); r[0] = (sectors - 1) << 4 | 5; r[1] = to; r[2] = 512 * sectors; r[3] = lba;
}
static void sl_kick(void) {
    if (sl.sent == sl.put) return;
    MEMORY_BARRIER(); pi_boot(); sc64_unlock();
    while (sl.sent != sl.put) {                                      /* the ring wraps once at most */
        uint32_t s = sl.sent % SL_SLOTS, k = sl.put - sl.sent; if (k > SL_SLOTS - s) k = SL_SLOTS - s;
        REG(0x00) = PhysicalAddr(sl_ring) + 16 * s; REG(0x04) = SL_RING + 16 * s; MEMORY_BARRIER(); REG(0x08) = 16 * k - 1; pi_idle(); REG(0x10) = 2; sl.sent += k; }
    io_w(SL_TAIL, sl.put % SL_SLOTS);
}
/* n single sectors; read j lands in the slot of ticket + j. Returns the first ticket, or -1: not open, or not enough free slots */
static int32_t sl_queue(const uint32_t *lba, int n) {
    if (!sl.on || n < 1 || n > sl_free()) return -1;
    uint32_t first = sl.put; for (int j = 0; j < n; j++) sl_add(sl.at + 512 * (sl.put % SL_SLOTS), 1, lba[j]);
    sl_kick(); return (int32_t)first;
}
/* 0: progress noted; -1: card error or the image went away (then sl_close) */
static int sl_poll(void) {
    pi_boot(); uint32_t s = io_r(SL_CTL);
    if (!(s >> 31) || (s >> 30 & 1)) return -1;
    sl.done += ((s >> 16) - sl.done) % SL_SLOTS; return 0;
}
static int sl_ready(uint32_t ticket) { return (int32_t)(sl.done - ticket) > 0; }
/* len bytes (even) from offset off (even) of a finished read into ram (8-byte aligned, not cached or invalidated by the caller) */
static void sl_take(uint32_t ticket, void *ram, uint32_t off, uint32_t len) {
    pi_boot(); REG(0x00) = PhysicalAddr(ram); REG(0x04) = 0x10000000u + sl.at + 512 * (ticket % SL_SLOTS) + off; MEMORY_BARRIER(); REG(0x0C) = len - 1; pi_idle(); REG(0x10) = 2;
}
