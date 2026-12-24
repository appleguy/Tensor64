/* sdf.h: Engram rows read behind the weight stream on today's image (p2), with ordinary cart-firmware commands. Built only with -DN1_SDF=1.
 * One 512-byte read at a time: 'I' (sector), then 's' into the cart's on-chip buffer, which cart bursts do not block. sf_step() runs between two bursts of the loader.
 * Rules: registers only at boot PI timing with interrupts off and the PI idle; no command while one is busy; nothing else may use the SD card or USB until sf_wait() or sf_drain(). */
#define SF_BUF 0x1FFE0000u
#define SF_ROW ((N1_ROW_BYTES + 7) & ~7)        /* bytes copied and kept per row: 64, or 72 for the 66-byte rows of the next setup (7 to a sector) */
#ifndef SF_SPIN
#define SF_SPIN 100                            /* us to wait for the short 'I' command inside a gap; 0: leave it for the next gap */
#endif
#define SF_LIMIT (46875u * 2000)               /* a command that takes 2 s is stuck */
enum { SF_IDLE, SF_RUN, SF_DONE, SF_BAD, SF_HUNG };
static struct { volatile int state; int j, n, sub; uint32_t row[8], lba[8], t, t0; uint32_t lists, ok, bad, steps, t_ask, t_done, t_need, t_max; } sf;
static uint8_t *sf_out;                        /* uncached: SF_ROW bytes per row */
/* A command moves on only between two bursts, so bursts are kept short while a list is running: a joined load would otherwise go up to 128 KiB (6 ms) without a
 * look, and the rows landed 6 ms after the token needed them (console). A list on the cart's own queue (sub 3) does not wait for the gaps */
#ifndef SF_BURST
#define SF_BURST 0x8000u
#endif
static inline uint32_t sf_burst(uint32_t k) { return sf.state == SF_RUN && sf.sub != 3 && k > SF_BURST ? SF_BURST : k; }
#ifdef N1_EMU                                  /* a model of the firmware: commands take time, rows come from the ROM's replay list, the checks stand in for the card */
#ifndef SF_EMU_US
#define SF_EMU_US 900
#endif
static struct { uint32_t a0, a1, sector, until, at[16], r; int busy, err, cnt; } fw; static uint8_t *sf_tmp;
static uint32_t sf_r(uint32_t a) { (void)io_r(0x10000000u); if (fw.busy && (int32_t)(TICKS_READ() - fw.until) >= 0) fw.busy = 0; return a == 0x1FFF0000u ? (uint32_t)fw.busy << 31 | (uint32_t)fw.err << 30 : 0; }
static void sf_w(uint32_t a, uint32_t v) {
    (void)io_r(0x10000000u); if (fw.busy) { n1_err = "model: register write while busy"; return; }
    if (a == 0x1FFF0004u) fw.a0 = v; else if (a == 0x1FFF0008u) fw.a1 = v;
    else { fw.r = fw.r * 1103515245u + 12345u; fw.busy = 1; fw.err = 0; fw.until = TICKS_READ() + 46875u * (v == 'I' ? 12 + (fw.r >> 16) % 20 : SF_EMU_US + (fw.r >> 16) % 300) / 1000;
        if (v == 'I') fw.sector = fw.a0; else if (v != 's' || fw.a1 != 1 || fw.a0 < SF_BUF || fw.a0 > SF_BUF + 7680 || (fw.a0 & 511)) n1_err = "model: bad SD command"; else { fw.at[(fw.a0 - SF_BUF) / 512] = fw.sector; fw.cnt++;
#ifdef SF_FAULT
            if (fw.cnt % SF_FAULT == 0) { fw.err = 1; fw.at[(fw.a0 - SF_BUF) / 512] = ~0u; }
#endif
#ifdef SF_HANG
            if (fw.cnt == SF_HANG) fw.until = TICKS_READ() + 0x7FFFFFFF;
#endif
        } }
}
static uint32_t n1_lba(uint32_t r) { return 5000 + r / N1_ROWS_PER_SECTOR; }
static uint32_t emu_row; static int emu_guess;     /* reading on past a guessed end: those rows are not in the replay, they read as zeros */
static void sf_take(int j) { pi_dma(PhysicalAddr(sf_tmp), 0x10000000u + n1_cart(IN_OFF + 4096 + N1_ROW_LOG * (emu_row + j)), N1_ROW_LOG); uint32_t h; memcpy(&h, sf_tmp, 4); int bad = h != sf.row[j] || fw.at[j] != n1_lba(h); if (bad && !emu_guess) n1_err = "model: wrong row"; memcpy(sf_out + SF_ROW * j, sf_tmp + 8, N1_ROW_BYTES); if (bad) memset(sf_out + SF_ROW * j, 0, N1_ROW_BYTES); }
#else
#define sf_r io_r
#define sf_w io_w
static uint32_t n1_lba(uint32_t r);
static void sf_take(int j) { pi_dma(PhysicalAddr(sf_out + SF_ROW * j), SF_BUF + 512 * j + N1_ROW_BYTES * (sf.row[j] % N1_ROWS_PER_SECTOR), SF_ROW); }
#endif
#if defined(N1_SDL) && !defined(N1_EMU)
static int32_t sl_first;                       /* sf.sub 3: the reads are on the cart's list */
static void sl_start(void) { if (!sl_have || (!sl.on && !sl_open(SL_AT))) return; sl_first = sl_queue(sf.lba, sf.n); if (sl_first >= 0) sf.sub = 3; }
static void sl_step(void) {
    if (TICKS_READ() - sf.t < 46875u * 3 / 10 * sf.n) return;    /* 0.3 ms per read: too early to ask */
    sf.steps++; int bad = sl_poll();
    if (!bad && !sl_ready(sl_first + sf.n - 1)) { if (TICKS_READ() - sf.t <= SF_LIMIT) return; bad = 1; }
    if (bad) { sl_close(); wait_ms(5); sf.bad++; sf.state = SF_BAD; return; }          /* the caller reads the rows the stock way */
    for (int j = 0; j < sf.n; j++) sl_take(sl_first + j, sf_out + SF_ROW * j, N1_ROW_BYTES * (sf.row[j] % N1_ROWS_PER_SECTOR), SF_ROW);
    uint32_t t = TICKS_READ() - sf.t0; sf.t_done += t; if (t > sf.t_max) sf.t_max = t; sf.state = SF_DONE;
}
#else
#define sl_start() ((void)0)
#endif
static void sf_cmd(int c, uint32_t a, uint32_t b) { sf_w(0x1FFF0004u, a); sf_w(0x1FFF0008u, b); sf_w(0x1FFF0000u, c); sf.t = TICKS_READ(); }
/* PI idle, interrupts off. Leaves boot timing when it did anything */
static void sf_step(void) {
    if (sf.state != SF_RUN) return;
#if defined(N1_SDL) && !defined(N1_EMU)
    if (sf.sub == 3) { sl_step(); return; }
#endif
    pi_boot(); uint32_t v = sf_r(0x1FFF0000u); sf.steps++;
    if (sf.sub == 0 && !(v >> 31)) { sf_cmd('I', sf.lba[sf.j], 0); sf.sub = 1; v = 1u << 31; }
    else if (sf.sub == 2 && !(v >> 30)) {      /* read j is in the buffer: take its row, start the next */
        sf_take(sf.j); if (++sf.j == sf.n) { uint32_t t = TICKS_READ() - sf.t0; sf.t_done += t; if (t > sf.t_max) sf.t_max = t; sf.state = SF_DONE; return; }
        sf_cmd('I', sf.lba[sf.j], 0); sf.sub = 1; v = 1u << 31; }
    if (sf.sub == 1) while (v >> 31 && TICKS_READ() - sf.t < 46875u * SF_SPIN / 1000) v = sf_r(0x1FFF0000u);
    if (v >> 31) { if (TICKS_READ() - sf.t > SF_LIMIT) sf.state = SF_HUNG; return; }
    if (v >> 30) { sf.bad++; sf.state = SF_BAD; return; }
    if (sf.sub == 1) { sf_cmd('s', SF_BUF + 512 * sf.j, 1); sf.sub = 2; }
}
/* before other SD or USB use: let a command that is still running end, and drop the rest */
static void sf_drain(void) {
    if (sf.state != SF_RUN) return;
#if defined(N1_SDL) && !defined(N1_EMU)
    if (sf.sub == 3) { disable_interrupts(); while (sf.state == SF_RUN) sl_step(); sf.state = SF_IDLE; pi_boot(); enable_interrupts(); return; }
#endif
    disable_interrupts(); pi_boot(); while (sf_r(0x1FFF0000u) >> 31) if (TICKS_READ() - sf.t > SF_LIMIT) { sf.state = SF_HUNG; break; }
    if (sf.state == SF_RUN) sf.state = SF_IDLE; enable_interrupts();
}
/* after a token. The error is raised only here: the demo's wait loops stop waiting once n1_err is set, so raising it inside a token leaves the rest of it computing on unfinished data */
static void sf_end(void) {
    sf_drain(); if (sf.state != SF_HUNG) return;
    n1_err = "SD stuck";
    disable_interrupts(); pi_boot(); if (!(sf_r(0x1FFF0000u) >> 31)) sf.state = SF_IDLE; enable_interrupts();   /* it ended after all: report it once */
}
/* first use of the rows. 1: they are in sf_out in the order asked; 0: use n1_row() */
static int sf_wait(void) {
    sf.t_need += TICKS_READ() - sf.t0;
    while (sf.state == SF_RUN) { disable_interrupts(); if (!ld.busy) { pi_idle(); sf_step(); } enable_interrupts(); }
    int ok = sf.state == SF_DONE; sf.ok += ok; if (sf.state != SF_HUNG) sf.state = SF_IDLE; return ok;
}
