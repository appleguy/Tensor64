/* Host-only harness for the same sequence, comparator, and telemetry. */
#include <assert.h>
#include <stdlib.h>
#define debugf printf
#define PIB_RESET() (PIB_STATE=0)
#define PIB_SYNC() ((void)0)
#define t64_crash_recovery_install() ((void)0)
#define debug_init_usblog() ((void)0)
#define debug_init_emulog() ((void)0)
#define sc64aux_init(x) ((void)0)
#define sc64aux_poll() ((void)0)
#define wait_ms(x) ((void)0)
#define t64_status_init(x,y) ((void)0)
#define data_cache_hit_writeback_invalidate(x,n) ((void)0)
#define data_cache_hit_invalidate(x,n) ((void)0)

static uint32_t PIB_STATE, test_mode = 0x03070a40u;
static unsigned count_reads;
static bool injected(const char *test) {
    const char *s=getenv("PIB_TEST");
    return s && !strcmp(s,test);
}
static bool pib_idle(void) {
    return !PIB_STATE;
}
static uint32_t t64_pi_read(void) {
    return test_mode;
}
static uint32_t t64_pi_set(uint32_t value) {
    if (injected("restore") && value==0x03070a40u) return test_mode;
    test_mode=value;
    if (injected("profile") && value==PIB_B) return PIB_A;
    return value;
}
static bool pib_transfer(uint32_t addr,uint32_t *dst,uint32_t length,uint32_t *ticks) {
    assert(test_mode==PIB_A || test_mode==PIB_B);
    assert(!((uintptr_t)dst & 7) && !(addr&7));
    assert(probe_cart_base_ok(PROBE_CART_BASE) && !probe_cart_base_ok(PROBE_CART_BASE+65536u));
    count_reads++;
    if (injected("timeout") && count_reads==66) return false;
    assert(!injected("timeout") || count_reads<66);
    static FILE *f;
    if (!f) f=fopen("boundary.z64","rb");
    assert(f);
    assert(fseek(f,(long)(addr-0x10000000u),SEEK_SET)==0);
    for (unsigned i=0;i<length/4;i++) {
        uint8_t q[4];
        assert(fread(q,1,4,f)==4);
        dst[i]=((uint32_t)q[0]<<24)|((uint32_t)q[1]<<16)|((uint32_t)q[2]<<8)|q[3];
    }
    *ticks=length/4+2;
    if (count_reads==3) {
        if (injected("after")) dst[length/4]^=1;
        if (injected("before")) dst[-1]^=1;
        if (injected("overflow")) for (unsigned i=0;i<=PIB_MAX_EDITS;i++) dst[i]^=0x80;
        if (injected("other")) dst[0]^=9;
        if (injected("high")) dst[2]^=0x12340000;
        if (injected("low")) dst[2]^=0x1234;
        if (injected("both")) dst[2]^=0x12345678;
        if (injected("dropped")) {dst[2]=dst[3];dst[6]=dst[7];}
        if (injected("state")) PIB_STATE=4;
    }
    if (injected("far") && count_reads==66) dst[777]^=42;
    return true;
}
