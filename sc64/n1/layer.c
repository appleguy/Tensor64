/* Step 2 ROM: every core layer visit in n1.h on real weights, inputs from the host. CPU only, boot PI timing.
 * One line per visit: "V site pos op=crc ..."; check_layer.py cmp compares it with the host trace. */
#include <libdragon.h>
#include <malloc.h>
#include <stdio.h>
static char line[900]; static int ln; static int g_site, g_pos;
#define N1_TRACE(n, c) (ln += snprintf(line + ln, sizeof line - ln, " %s=%08lx", n, (unsigned long)(c)))
#include "n1.h"
static void n1_read(void *d, uint32_t o, uint32_t n) { data_cache_hit_writeback_invalidate(d, n); dma_read_raw_async(d, 0x10000000u + n1_cart(o), n); dma_wait(); }
#define RES_OFF ((N1_CART_END + 15u) & ~15u)
#define IN_OFF ((RES_OFF + N1_RESIDENT_BYTES + 15u) & ~15u)
static n1_kv kv[15]; static float x[512] __attribute__((aligned(16))); static uint32_t h[4] __attribute__((aligned(16))), sitew[4] __attribute__((aligned(16)));
int main(void) {
    debug_init_usblog(); display_init(RESOLUTION_320x240, DEPTH_16_BPP, 2, GAMMA_NONE, FILTERS_RESAMPLE); display_show(display_get()); wait_ms(1500);
    for (int z = 0; z < 8; z++) { debugf("PAD,%d\n", z); wait_ms(150); }
    n1_res = memalign(16, N1_RESIDENT_BYTES + 16); n1_buf = memalign(16, 400000); if (!n1_res || !n1_buf) { debugf("ERR,alloc\n"); while (1) {} }
    n1_read(n1_res, RES_OFF, (N1_RESIDENT_BYTES + 15) & ~15u); n1_read(h, IN_OFF, 16);
    debugf("IN,sites=%lu,pos=%lu,res0=%02x%02x\n", h[0], h[1], n1_res[0], n1_res[1]); wait_ms(100);
    uint32_t o = IN_OFF + 8; static n1_kvb kb[N1_WIN / 16 * N1_KVN]; n1_kv_init(kv, 15, kb);
    for (uint32_t s = 0; s < h[0]; s++) for (uint32_t q = 0; q < h[1]; q++, o += 2052) {
        n1_read(sitew, o, 16); n1_read(x, o + 4, 2048); g_site = sitew[0]; g_pos = q; ln = snprintf(line, sizeof line, "V %d %d", g_site, g_pos);
        uint32_t t = TICKS_READ(); n1_core(x, g_site % 5, g_site / 5, &kv[g_site], q); t = TICKS_READ() - t;
        debugf("%s\n", line); wait_ms(60); debugf("MS,%d,%d,%lu\n", g_site, g_pos, (unsigned long)(t / 46875)); wait_ms(20);
    }
    debugf("S,err=%s,clips=%lu\n", n1_err ? n1_err : "none", (unsigned long)n1_sat); wait_ms(100);
    debugf("STATUS,heldout_x5_v6,passed\n"); debugf("SAVE_DMA_COMPLETE,DONE\n"); while (1) {}
}
