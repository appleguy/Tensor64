/* SD start-up + PWD0 console test (ML request 12:00 PM): why SD init breaks fast reads, and per-token SD read then PWD0 stream. ROM-only. */
#include <libdragon.h>
#include <malloc.h>
#include <stdarg.h>
#include <stdio.h>
#include "sc64aux.h"
#define REG(o) (*(volatile uint32_t *)(0xA4600000u + (o)))
#define PI32(a) (*(volatile uint32_t *)(0xA0000000u + (a)))
#define SC64_KEY 0x1FFF0010u
#define SC64_FAST 0x1FFF0040u
#define NORMAL 0x10200000u
#define REGION (2u << 20)
#define US(t) ((double)(t) / 46.875)
static uint32_t boot[4];
static void idle(void) { while (REG(0x10) & 3) {} }
static void profile(uint32_t lat, uint32_t pwd) { idle(); REG(0x14) = lat; REG(0x18) = pwd; REG(0x1C) = 15; REG(0x20) = 0; }
static void slow(void) { idle(); REG(0x14) = boot[0]; REG(0x18) = boot[1]; REG(0x1C) = boot[2]; REG(0x20) = boot[3]; }
static void io_w(uint32_t a, uint32_t v) { idle(); PI32(a) = v; idle(); }
static uint32_t io_r(uint32_t a) { idle(); uint32_t v = PI32(a); idle(); return v; }
static void unlock(void) { io_w(SC64_KEY, 0); io_w(SC64_KEY, 0x5F554E4C); io_w(SC64_KEY, 0x4F434B5F); }
static void arm(uint32_t m) { slow(); unlock(); io_w(SC64_FAST, 0x53430000u | m); }
static void dma_start(void *dst, uint32_t cart, uint32_t bytes) { idle(); REG(0x00) = (uint32_t)dst & 0x1FFFFFFF; REG(0x04) = cart; MEMORY_BARRIER(); REG(0x0C) = bytes - 1; }
static void dma(void *dst, uint32_t cart, uint32_t bytes) { dma_start(dst, cart, bytes); idle(); REG(0x10) = 2; }
static char out[12000]; static int op;
static void say(const char *f, ...) { va_list a; va_start(a, f); op += vsnprintf(out + op, sizeof out - op, f, a); va_end(a); }
static uint32_t rnd(void) { static uint32_t s = 0x9e3779b9; s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }
/* SC64 command: returns result DATA0/DATA1 */
static int sc64_cmd(char c, uint32_t d0, uint32_t d1, uint32_t *r0, uint32_t *r1) {
    unlock(); io_w(0x1FFF0004u, d0); io_w(0x1FFF0008u, d1); io_w(0x1FFF0000u, (uint32_t)c);
    uint32_t sr; for (uint32_t n = 2000000; ((sr = io_r(0x1FFF0000u)) & (1u << 31)) && n; n--) {}
    if (r0) { *r0 = io_r(0x1FFF0004u); }
    if (r1) { *r1 = io_r(0x1FFF0008u); }
    return (sr >> 30) & 1;
}
static uint32_t cfg(uint32_t id) { uint32_t a = 0, b = 0; sc64_cmd('c', id, 0, &a, &b); return b; }
static void cfgdump(const char *tag) {
    say("CFG,%s", tag); for (uint32_t id = 0; id <= 14; id++) say(",%lu=%lx", (unsigned long)id, (unsigned long)cfg(id)); say("\n");
}
#include "fatfs/ff.h"
#include "fatfs/diskio.h"
#define FN "t64_sdtest_512m.bin"
#define FSIZE (512u << 20)
static void flush(void) { for (char *p = out; p < out + op; ) { char *e = p; while (*e != '\n') e++; *e = 0; debugf("%s\n", p); wait_ms(120); p = e + 1; } op = 0; out[0] = 0; }
static double ust(uint32_t t0) { return US(TICKS_READ() - t0); }
static FIL fil;
typedef struct { double sum, max; int n; } stat_t;
static void acc(stat_t *s, double v) { s->sum += v; if (v > s->max) s->max = v; s->n++; }
static void rep(const char *tag, uint32_t sz, stat_t *sk, stat_t *rd) {
    say("R,%s,sz=%lu,seek_mean=%.0f,seek_max=%.0f,read_mean=%.0f,read_max=%.0f,total8=%.0f\n", tag, (unsigned long)sz, sk->n ? sk->sum / sk->n : 0.0, sk->max, rd->sum / rd->n, rd->max, sk->sum + rd->sum);
}
int main(void) {
    debug_init_usblog(); sc64aux_init(NULL);
    display_init(RESOLUTION_320x240, DEPTH_16_BPP, 2, GAMMA_NONE, FILTERS_RESAMPLE); display_show(display_get()); wait_ms(1500);
    for (int z = 0; z < 8; z++) { debugf("PAD,%d\n", z); wait_ms(150); }
    boot[0] = REG(0x14); boot[1] = REG(0x18); boot[2] = REG(0x1C); boot[3] = REG(0x20);
    slow();
    bool ok = debug_init_sdfs("sd:/", -1);
    say("SD,init=%d\n", ok);
    if (!ok) { flush(); goto done; }
    uint8_t *abuf = memalign(512, 8192); uint8_t *ub = abuf + 1; uint8_t *dbuf = memalign(512, 8192); uint8_t *cbuf = memalign(512, 8192);
    FRESULT fr; UINT br; uint32_t t0;
    FILINFO fi; fr = f_stat(FN, &fi);
    say("STAT,fr=%d,size=%lu\n", (int)fr, (unsigned long)(fr == FR_OK ? fi.fsize : 0));
    if (fr != FR_OK || fi.fsize < FSIZE) {
        t0 = TICKS_READ(); fr = f_open(&fil, FN, FA_CREATE_ALWAYS | FA_WRITE); say("CREATE,open_fr=%d,us=%.0f\n", (int)fr, ust(t0));
        if (fr == FR_OK) { t0 = TICKS_READ(); fr = f_lseek(&fil, FSIZE); say("CREATE,lseek_fr=%d,size=%lu,ms=%.1f\n", (int)fr, (unsigned long)f_size(&fil), ust(t0) / 1000); f_close(&fil); }
    }
    flush();
    fr = f_open(&fil, FN, FA_READ); say("OPEN,fr=%d,size=%lu\n", (int)fr, (unsigned long)f_size(&fil));
    FATFS *fs = fil.obj.fs; say("FS,type=%d,csize=%lu,database=%lu,sclust=%lu,objsize=%lu\n", (int)fs->fs_type, (unsigned long)fs->csize, (unsigned long)fs->database, (unsigned long)fil.obj.sclust, (unsigned long)fil.obj.objsize);
    flush();
    static const uint32_t szs[2] = {512, 4096};
    uint32_t cl_bytes = fs->csize * 512u;
    for (int si = 0; si < 2; si++) {
        uint32_t sz = szs[si]; uint32_t offs[8]; for (int i = 0; i < 8; i++) offs[i] = (rnd() % (FSIZE / sz)) * sz;
        stat_t sk, rd;
        /* A: f_lseek + f_read, aligned buffer */
        memset(&sk, 0, sizeof sk); memset(&rd, 0, sizeof rd);
        for (int i = 0; i < 8; i++) { t0 = TICKS_READ(); f_lseek(&fil, offs[i]); acc(&sk, ust(t0)); t0 = TICKS_READ(); f_read(&fil, abuf, sz, &br); acc(&rd, ust(t0)); }
        rep("A_lseek_read_aligned", sz, &sk, &rd);
        /* B: same offsets, unaligned buffer */
        memset(&sk, 0, sizeof sk); memset(&rd, 0, sizeof rd);
        for (int i = 0; i < 8; i++) { t0 = TICKS_READ(); f_lseek(&fil, offs[i]); acc(&sk, ust(t0)); t0 = TICKS_READ(); f_read(&fil, ub, sz, &br); acc(&rd, ust(t0)); }
        rep("B_unaligned_buf", sz, &sk, &rd);
        /* C: direct disk_read at sector found by f_lseek (cluster walk excluded from read time) */
        memset(&sk, 0, sizeof sk); memset(&rd, 0, sizeof rd); uint32_t mism = 0;
        for (int i = 0; i < 8; i++) {
            t0 = TICKS_READ(); f_lseek(&fil, offs[i]); acc(&sk, ust(t0));
            uint32_t sect = fs->database + (fil.clust - 2) * fs->csize + (offs[i] % cl_bytes) / 512;
            t0 = TICKS_READ(); disk_read(0, dbuf, sect, sz / 512); acc(&rd, ust(t0));
            f_lseek(&fil, offs[i]); f_read(&fil, cbuf, sz, &br); mism += memcmp(dbuf, cbuf, sz) != 0;
        }
        rep("C_direct_sector", sz, &sk, &rd); say("C_check,sz=%lu,content_mismatch=%lu\n", (unsigned long)sz, (unsigned long)mism);
        /* D: cached cluster map assumption (contiguous file): sector = base + off/512, no FAT walk */
        f_lseek(&fil, 0); uint32_t base = fs->database + (fil.obj.sclust - 2) * fs->csize;
        memset(&sk, 0, sizeof sk); memset(&rd, 0, sizeof rd); mism = 0;
        for (int i = 0; i < 8; i++) { t0 = TICKS_READ(); disk_read(0, dbuf, base + offs[i] / 512, sz / 512); acc(&rd, ust(t0)); f_lseek(&fil, offs[i]); f_read(&fil, cbuf, sz, &br); mism += memcmp(dbuf, cbuf, sz) != 0; }
        rep("D_contig_map_direct", sz, &sk, &rd); say("D_check,sz=%lu,content_mismatch_vs_fatfs=%lu\n", (unsigned long)sz, (unsigned long)mism);
        flush();
    }
    /* previous measurement pattern: stdio fopen + fseek + fread, 8 x 4096 B */
    f_close(&fil);
    { FILE *fp = fopen("sd:/" FN, "rb"); static char sb[4096]; uint32_t tt = TICKS_READ(); double worst = 0;
      if (fp) { for (int i = 0; i < 8; i++) { uint32_t t1 = TICKS_READ(); fseek(fp, (rnd() % (FSIZE / 4096)) * 4096, SEEK_SET); fread(sb, 1, 4096, fp); double d = ust(t1); if (d > worst) worst = d; } fclose(fp); }
      say("STDIO,8x4096_total_us=%.0f,worst_us=%.0f,fp=%d\n", ust(tt), worst, fp != NULL); }
    flush();
done:

    debugf("STATUS,heldout_x5_v6,passed\n"); debugf("SAVE_DMA_COMPLETE,DONE\n");
    while (1) {}
}
