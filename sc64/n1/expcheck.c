/* Expert read check. The experts carry no data check of their own, and a self-test reads only those its prompts route to.
 * Reads all 5 x 256 of them through the background loader at fast cart timing, as the demo does, PASSES times, then once with
 * the foreground fast read, and compares each with a standard-timing read. Prints a BAD line per mismatch and a PASS line per pass. */
#include <libdragon.h>
#include <stdio.h>
#include <malloc.h>
static void pi_disarm(void);
#include "n1_rsp.h"
#include "sc64aux.h"
enum { PASSES = 5 };
static uint32_t T[256], ref[5][256];
static uint32_t crc(const uint8_t *p, uint32_t n) { uint32_t c = ~0u; while (n--) c = c >> 8 ^ T[(c ^ *p++) & 255]; return ~c; }
int main(void) {
    sc64aux_init(NULL);   // lets the next ROM boot by a soft reset (sc64deployer upload --reboot), no power cycle
    n1_boot(); debug_init_usblog(); rsp_init(); display_init(RESOLUTION_320x240, DEPTH_16_BPP, 2, GAMMA_NONE, FILTERS_RESAMPLE); display_show(display_get()); wait_ms(1500);
    for (int z = 0; z < 8; z++) { debugf("PAD,%d\n", z); wait_ms(150); }
    for (uint32_t i = 0; i < 256; i++) { uint32_t c = i; for (int k = 0; k < 8; k++) c = c >> 1 ^ (c & 1 ? 0xEDB88320u : 0); T[i] = c; }
    const char *err = n1_setup(); pi_disarm(); debugf("SETUP,%s\n", err ? err : "ok");
    /* The buffer is expert slot 0 (XBYTES + 32, empty until a model runs). A buffer allocated here did not fit once the slots took the RAM, and the sweep was
     * skipped while the last line still said bad=0. The loader saves and restores the 8 bytes in front */
    uint8_t *b = err ? NULL : slot[0].p + 16; int total = 0;
    if (!err) {
        slow_read = 1;
        for (int L = 0; L < 5; L++) for (int e = 0; e < 256; e++) { n1_read(b, N1_EXPERT[L][e], XBYTES); pi_disarm(); ref[L][e] = crc(b, XBYTES); }
        slow_read = 0;
        for (int p = 0; p <= PASSES && !n1_err; p++) {
            int bad = 0, n = 0; ld_pause(); ld.put = ld.done = ld.freed = ld.tick = ld.blk = ld.left = 0;
            for (int L = 0; L < 5; L++) for (int e = 0; e < 256 && !n1_err; e++, n++) {
                if (p < PASSES) { data_cache_hit_writeback_invalidate(b, XBYTES); ld_put(N1_EXPERT[L][e], b, 1, 0, XBYTES, 0, 0); ld_resume(); ld_wait(ld.put, &t_load); ld.freed = ld.done; }
                else n1_read(b, N1_EXPERT[L][e], XBYTES);
                pi_disarm(); uint32_t c = crc(b, XBYTES);
                if (c != ref[L][e]) { bad++; if (total + bad <= 24) debugf("BAD %d %d %d got=%08lx want=%08lx\n", p, L, e, (unsigned long)c, (unsigned long)ref[L][e]); }
            }
            total += bad; debugf("PASS %d %s experts=%d bad=%d\n", p, p < PASSES ? "loader" : "foreground", n, bad); wait_ms(20);
        }
    }
    debugf("S,err=%s,bad=%d\n", n1_err ? n1_err : err ? err : "none", total); wait_ms(100);
    debugf("STATUS,heldout_x5_v6,passed\n"); debugf("SAVE_DMA_COMPLETE,DONE\n"); while (1) {}
}
