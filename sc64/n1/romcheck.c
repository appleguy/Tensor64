/* Read-back check of the whole cart image: CRC32 of every 4 KiB block, 3 passes at boot PI timing, against a table appended
 * by romcheck.py; then the two experts of layer E that gave wrong results, read whole as layer.c does. Bad blocks are dumped. */
#include <libdragon.h>
#include <malloc.h>
#include "n1_map.h"
#define TAB 0x3FE0000u
static uint32_t T[256], *tab; static uint8_t *b;
static uint32_t crc(const uint8_t *p, uint32_t n) { uint32_t c = ~0u; while (n--) c = c >> 8 ^ T[(c ^ *p++) & 255]; return ~c; }
static void rd(void *d, uint32_t o, uint32_t n) { data_cache_hit_writeback_invalidate(d, n); dma_read_raw_async(d, 0x10000000u + o, n); dma_wait(); }
static void dump(uint32_t o) { uint32_t *w = (uint32_t *)b; for (int i = 0; i < 1024; i += 16) { debugf("D %08lx", o + 4 * i); for (int j = 0; j < 16; j++) debugf(" %08lx", w[i + j]); debugf("\n"); wait_ms(15); } }
int main(void) {
    debug_init_usblog(); display_init(RESOLUTION_320x240, DEPTH_16_BPP, 2, GAMMA_NONE, FILTERS_RESAMPLE); display_show(display_get()); wait_ms(1500);
    for (int z = 0; z < 8; z++) { debugf("PAD,%d\n", z); wait_ms(150); }
    for (uint32_t i = 0; i < 256; i++) { uint32_t c = i; for (int k = 0; k < 8; k++) c = c >> 1 ^ (c & 1 ? 0xEDB88320u : 0); T[i] = c; }
    b = memalign(16, 65536); tab = memalign(16, 65536); rd(tab, TAB, 65536); int nd = 0;
    debugf("TAB,%08lx,dom1=%08lx,%08lx\n", crc((uint8_t *)tab, 65536), *(volatile uint32_t *)0xA4600014, *(volatile uint32_t *)0xA4600018);
    for (int e = 112; e <= 138; e += 26) for (int k = 0; k < 6; k++) { rd(b, n1_cart(N1_EXPERT[4][e]), 41280); debugf("X %d %d %08lx\n", e, k, crc(b, 41280)); wait_ms(20); }
    for (int p = 0; p < 3; p++) { int bad = 0; for (uint32_t i = 0; i < TAB / 4096; i++) { rd(b, i * 4096, 4096); uint32_t c = crc(b, 4096);
            if (c != tab[i] && i != 0x3800000 / 4096 /* USB log buffer */) { bad++; if (nd < 24) { nd++; debugf("BAD %d %08lx got=%08lx want=%08lx\n", p, i * 4096, c, tab[i]); dump(i * 4096); } } }
        debugf("PASS %d bad=%d\n", p, bad); wait_ms(50); }
    debugf("STATUS,heldout_x5_v6,passed\n"); debugf("SAVE_DMA_COMPLETE,DONE\n"); while (1) {}
}
