/* sdmem.h: the sectors a token needs, over sdlist.h (Astra's driver list, astra/turns-20261223/09-answers-memory/RESULT-3.md).
 * sm_want(lba) names a 512 B slot in spare cartridge RAM that holds, or will hold, that sector: a sector already there is not read again
 * (repeats within a token, and hot sectors across tokens), adjacent sectors into adjacent slots share one card job, and any number of jobs
 * feeds through the 63-slot ring as it drains. Call sm_pump() between bursts. A slot stays put until the second sm_begin() after it was
 * last wanted, so one search can be queued while the previous one is being used. Rules of sdlist.h apply (interrupts off, PI idle; no
 * firmware SD command and no USB while reads are outstanding: sm_drain() first). */
#ifndef SM_SLOTS
#define SM_SLOTS 1024u                          /* 512 KiB of cartridge RAM */
#endif
#define SM_HASH 2048u
static struct { uint32_t at, gen, next, q_put, q_get, hits, reads, jobs, fails; } sm;
static uint32_t sm_lba[SM_SLOTS], sm_seq[SM_SLOTS], sm_used[SM_SLOTS];       /* sector held (~0: none), ticket of the job that fills it, last sm_begin() that wanted it */
static uint16_t sm_head[SM_HASH], sm_link[SM_SLOTS];                         /* hash chains, slot + 1 */
static struct { uint32_t lba; uint16_t slot, n; } sm_q[SM_SLOTS];             /* jobs not yet in the ring */

static uint32_t sm_hash(uint32_t lba) { return (lba * 2654435761u) >> 16 & (SM_HASH - 1); }
/* forgets everything held: a new model or card file, or after an error */
static void sm_clear(void) {
    memset(sm_lba, 0xFF, sizeof sm_lba); memset(sm_head, 0, sizeof sm_head); memset(sm_used, 0, sizeof sm_used);
    sm.gen = 2; sm.next = sm.q_put = sm.q_get = 0;
}
static int sm_open(uint32_t at) { sm.at = at; sm_clear(); return sl_open(at); }
static void sm_fail(void) { sl_close(); sm_clear(); sm.fails++; }    /* the caller reads the stock way, after 5 ms */
static void sm_begin(void) { sm.gen++; }
static uint32_t sm_addr(uint32_t slot) { return 0x10000000u + sm.at + 512 * slot; }
/* -1: not open, or no slot free of the last two searches: take what is ready first. Want sectors in the order they are needed; in that order, sorted runs merge */
static int sm_want(uint32_t lba) {
    if (!sl.on) return -1;
    for (uint32_t k = sm_head[sm_hash(lba)]; k; k = sm_link[k - 1]) if (sm_lba[k - 1] == lba) { sm_used[k - 1] = sm.gen; sm.hits++; return (int)(k - 1); }
    if (sm.q_put - sm.q_get >= SM_SLOTS) return -1;
    uint32_t s = 0, i = 0;
    for (; i < SM_SLOTS; i++) { s = sm.next; sm.next = (sm.next + 1) % SM_SLOTS; if (sm_used[s] + 1 < sm.gen) break; }
    if (i == SM_SLOTS) return -1;
    if (sm_lba[s] != ~0u) { uint16_t *p = &sm_head[sm_hash(sm_lba[s])]; while (*p && *p != s + 1) p = &sm_link[*p - 1]; if (*p) *p = sm_link[s]; }
    sm_lba[s] = lba; sm_used[s] = sm.gen; sm_link[s] = sm_head[sm_hash(lba)]; sm_head[sm_hash(lba)] = s + 1; sm.reads++;
    uint32_t pending = sm.q_put - sm.q_get;
    if (pending) { uint32_t l = (sm.q_put - 1) % SM_SLOTS;
        if (sm_q[l].lba + sm_q[l].n == lba && sm_q[l].slot + sm_q[l].n == s && sm_q[l].n < 16) { sm_q[l].n++; sm_seq[s] = sl.put + pending - 1; return (int)s; } }
    sm_q[sm.q_put % SM_SLOTS].lba = lba; sm_q[sm.q_put % SM_SLOTS].slot = s; sm_q[sm.q_put % SM_SLOTS].n = 1; sm.q_put++;
    sm_seq[s] = sl.put + pending; sm.jobs++;                            /* jobs keep their order, so the ticket is known now */
    return (int)s;
}
/* notes what has arrived and tops the ring up. -1: card error, everything dropped */
static int sm_pump(void) {
    if (!sl.on) return -1;
    if (sm.q_get == sm.q_put && sl.done == sl.put) return 0;
    if (sl_poll()) { sm_fail(); return -1; }
    while (sm.q_get != sm.q_put && sl_free() > 0) { uint32_t j = sm.q_get++ % SM_SLOTS; sl_add(sm.at + 512 * sm_q[j].slot, sm_q[j].n, sm_q[j].lba); }
    sl_kick(); return 0;
}
static int sm_ready(int slot) { return sl_ready(sm_seq[slot]); }
static int sm_busy(void) { return sm.q_get != sm.q_put || sl.done != sl.put; }
/* before any firmware SD or USB use. -1: it did not finish in `ms` and was cancelled */
static int sm_drain(uint32_t ms) {
    for (uint32_t t = TICKS_READ(); sl.on && sm_busy();) { if (sm_pump()) return -1; if (TICKS_READ() - t > 46875u * ms) { sm_fail(); return -1; } }
    return sl.on ? 0 : -1;
}
/* len bytes (even) from offset off of a ready slot, at boot timing */
static void sm_take(int slot, void *ram, uint32_t off, uint32_t len) {
    pi_boot(); REG(0x00) = PhysicalAddr(ram); REG(0x04) = sm_addr(slot) + off; MEMORY_BARRIER(); REG(0x0C) = len - 1; pi_idle(); REG(0x10) = 2;
}
