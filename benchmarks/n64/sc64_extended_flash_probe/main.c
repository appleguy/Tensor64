/* Physical SC64 extended flash PI read probe. Each measured DMA is CRC checked. */
#include <stdint.h>
#include <stdbool.h>
#include <malloc.h>
#include <libdragon.h>
#include "../crash_recovery.h"
#include "../common/t64_status.h"
#define TPS 46875000u
#define R32(a) (*(volatile uint32_t *)(a))
#define DRAM R32(0xA4600000u)
#define CART R32(0xA4600004u)
#define LEN R32(0xA460000Cu)
#define STATUS R32(0xA4600010u)
#define LAT R32(0xA4600014u)
#define PWD R32(0xA4600018u)
#define PGS R32(0xA460001Cu)
#define RLS R32(0xA4600020u)
#define MAX_BYTES 1048576u
static uint8_t *buf;
static uint32_t saved_dt, saved_crc, saved_expected;
static void timing(unsigned pwd, unsigned rls) { LAT=5; PWD=pwd; PGS=15; RLS=rls; }
static uint8_t pattern(uint32_t i) { uint32_t x=i*0x9e3779b9u+0x6d2b79f5u; x^=x>>16; x*=0x85ebca6bu; x^=x>>13; return x>>24; }
static uint32_t crcstep(uint32_t c, uint8_t x) { c ^= x; for (int b=0;b<8;b++) c=(c>>1) ^ (0xedb88320u & -(c&1u)); return c; }
static bool read_one(uint32_t base, uint32_t off, uint32_t n, unsigned pwd, unsigned rls, const char *kind, unsigned rep) {
    uint32_t expected=~0u;
    for (uint32_t i=0;i<n;i++) expected=crcstep(expected,pattern(off+i));
    expected=~expected;
    data_cache_hit_writeback_invalidate(buf,n);
    disable_interrupts(); timing(pwd,rls);
    uint32_t t=TICKS_READ();
    while (STATUS & 3u) { if ((uint32_t)(TICKS_READ()-t)>2u*TPS) { STATUS=3; timing(5,1); enable_interrupts(); debugf("FLASH_ERROR,prebusy\n"); return false; } }
    t=TICKS_READ(); DRAM=(uint32_t)buf & 0x1fffffffu; CART=base+off; LEN=n-1;
    while (STATUS & 3u) { if ((uint32_t)(TICKS_READ()-t)>2u*TPS) { STATUS=3; timing(5,1); enable_interrupts(); debugf("FLASH_ERROR,timeout\n"); return false; } }
    uint32_t dt=TICKS_READ()-t;
    timing(5,1); enable_interrupts();
    data_cache_hit_invalidate(buf,n);
    uint32_t got=~0u; for (uint32_t i=0;i<n;i++) got=crcstep(got,buf[i]); got=~got;
    if (kind[0]=='j' && kind[5]=='s') { saved_dt=dt; saved_crc=got; saved_expected=expected; return got==expected; }
    debugf("FLASH_READ,kind=%s,base=%08lx,off=%lu,n=%lu,pwd=%u,rls=%u,rep=%u,ticks=%lu,crc=%08lx,expected=%08lx\n",kind,(unsigned long)base,(unsigned long)off,(unsigned long)n,pwd,rls,rep,(unsigned long)dt,(unsigned long)got,(unsigned long)expected);
    return got==expected;
}
static bool enable_extended(void) {
    io_write(0x1fff0010u,0); io_write(0x1fff0010u,0x5f554e4cu); io_write(0x1fff0010u,0x4f434b5fu);
    io_write(0x1fff0004u,14); io_write(0x1fff0008u,1); io_write(0x1fff0000u,'C');
    uint32_t t=TICKS_READ(), st; do { st=io_read(0x1fff0000u); if ((uint32_t)(TICKS_READ()-t)>TPS) return false; } while (st & 0x80000000u);
    return !(st & 0x40000000u);
}
int main(void) {
    t64_crash_recovery_install();
    t64_status_init("sc64_extended_flash_probe", T64_BUILD_SHA);
    if (!debug_init_usblog()) return 1;
    if (!enable_extended()) { debugf("FLASH_ERROR,enable_config14\n"); return 1; }
    buf=memalign(64,MAX_BYTES); if (!buf) { debugf("FLASH_ERROR,alloc\n"); return 1; }
    const uint32_t sizes[]={4096,16384,65536,262144,1048576};
    const uint32_t bases[]={0x10800000u,0x14000000u};
    for (unsigned b=0;b<2;b++) for (unsigned s=0;s<5;s++) for (unsigned r=0;r<2;r++)
        if (!read_one(bases[b],0,sizes[s],40,3,"sweep",r)) goto fail;
    for (unsigned b=0;b<2;b++) for (unsigned r=0;r<2;r++) {
        uint32_t t=TICKS_READ(); while ((uint32_t)(TICKS_READ()-t)<TPS/10u) {}
        if (!read_one(bases[b],0,4096,40,3,"idle100ms",r)) goto fail;
        if (!read_one(bases[b],524288,4096,40,3,"jump_source",r)) goto fail;
        bool jump_ok=read_one(bases[b],0,4096,40,3,"jump_target",r);
        debugf("FLASH_READ,kind=jump_source,base=%08lx,off=524288,n=4096,pwd=40,rls=3,rep=%u,ticks=%lu,crc=%08lx,expected=%08lx\n",(unsigned long)bases[b],r,(unsigned long)saved_dt,(unsigned long)saved_crc,(unsigned long)saved_expected);
        if (!jump_ok) goto fail;
    }
    for (int pwd=39;pwd>=1;pwd--) for (unsigned r=0;r<2;r++)
        if (!read_one(0x14000000u,0,65536,pwd,3,"faster",r)) { debugf("FLASH_DONE,baseline=pass,faster_first_error_pwd=%d\n",pwd); return 0; }
    debugf("FLASH_DONE,baseline=pass,faster_first_error_pwd=none\n"); return 0;
fail: debugf("FLASH_DONE,baseline=fail\n"); return 1;
}
