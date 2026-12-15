/* Host-only harness for the same sequence, comparator, and telemetry. */
#include <assert.h>
#include <stdlib.h>
#define debugf printf
#define PIT_RESET() (PIT_STATE=0)
#define PIT_SYNC() ((void)0)
#define t64_crash_recovery_install() ((void)0)
#define debug_init_usblog() ((void)0)
#define debug_init_emulog() ((void)0)
#define sc64aux_init(x) ((void)0)
#define sc64aux_poll() ((void)0)
#define wait_ms(x) ((void)0)
#define t64_status_init(x,y) ((void)0)
#define data_cache_hit_writeback_invalidate(x,n) ((void)0)
#define data_cache_hit_invalidate(x,n) ((void)0)

static uint32_t PIT_STATE, test_mode = 0x03070a40u;
static unsigned count_reads;
static bool injected(const char *test) {
    const char *s=getenv("PIT_TEST");
    return s && !strcmp(s,test);
}
static bool pit_idle(void) {
    return !PIT_STATE;
}
static uint32_t t64_pi_read(void) {
    return test_mode;
}
static uint32_t t64_pi_set(uint32_t value) {
    if (injected("restore") && value==0x03070a40u) return test_mode;
    test_mode=value;
    if (injected("profile") && value==mode[0]) return mode[3];
    return value;
}
static bool pit_transfer(uint32_t cart, uint32_t *dst, uint32_t len, uint32_t *ticks) {
    static unsigned char raw[0x3700000];
    if (!count_reads) {
        FILE *f=fopen("boundary.z64","rb");
        assert(f && fread(raw,1,sizeof(raw),f)==sizeof(raw));
        fclose(f);
    }
    assert(test_mode!=0x03070a40u);
    unsigned p=cart-0x10000000u;
    assert(len>=16 && len<=40 && len%8==0 && cart%8==0 && p+len<=sizeof(raw));
    assert(((uintptr_t)dst%16)==0);
    for(unsigned j=0;j<len/4;j++) {
        unsigned at=p+4*j;
        dst[j]=((uint32_t)raw[at]<<24)|((uint32_t)raw[at+1]<<16)|((uint32_t)raw[at+2]<<8)|raw[at+3];
    }
    unsigned k=count_reads++;
    *ticks=100+k%5;
    if (k==2) {
        if (injected("low")) dst[0]^=1;
        if (injected("high")) dst[0]^=1u<<20;
        if (injected("after")) dst[len/4]^=1;
        if (injected("before")) dst[-1]^=1;
        if (injected("elapsed")) *ticks=1000001;
        if (injected("state")) PIT_STATE=4;
        if (injected("timeout")) {PIT_STATE=3;return false;}
    }
    if (injected("multi") && (k==831 || k==832 || k==212991)) {
        dst[0]^=0x10001;
        dst[len/4-1]^=0x20000;
    }
    if (injected("lead8") && !(k%832) && ((p+8)&131071u)==0) dst[2]^=0x40000;
    if (injected("overflow")) for (unsigned j=0;j<len/4;j++) dst[j]^=1;
    if (injected("cumulative")) dst[0]^=1;
    return true;
}
