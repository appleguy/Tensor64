#define OP __attribute__((noinline,noclone)) static void
typedef void (*operation)(void);
static struct { const char *name; unsigned count[5], witness; } rows[CASES];
static unsigned used, bad, tuple;
static _Alignas(16) uint8_t ref[8192];

static inline unsigned ticks(void)
{
    unsigned v;
    __asm__ volatile("mfc0 %0,$9" : "=r"(v) :: "memory");
    return v;
}
static unsigned profile(void)
{
    volatile uint32_t *p=(volatile uint32_t *)0xa4600014u;
    return (p[0]&255)|((p[1]&255)<<8)|((p[2]&255)<<16)|((p[3]&255)<<24);
}
static void put(unsigned i, float f)
{
    uint32_t x=bits_of(f);
    for (unsigned j=0;j<4;++j) buffer[i*4+j]=(uint8_t)(x>>(8*j));
}
static float fixture(unsigned i)
{
    return ((int)((i*193+17)%1021)-510)*0x1p-9f;
}
static void measure(const char *name, operation setup, operation op, const void *out, size_t n)
{
    if (used>=CASES || n>sizeof ref) { ++bad; return; }
    if (setup) setup();
    op();
    memcpy(ref,out,n);
    rows[used].name=name;
    memcpy(&rows[used].witness,out,4);
    for (unsigned i=0;i<5;++i) {
        if (setup) setup();
        if (!i) data_cache_writeback_invalidate_all();
        unsigned start=ticks();
        op();
        unsigned elapsed=ticks()-start;
        rows[used].count[i]=elapsed;
        bad+=!elapsed || elapsed>=TICKS_FROM_MS(1000) || memcmp(ref,out,n)!=0;
    }
    ++used;
}
#define RUN(label,setup,fn,out) measure(label,setup,fn,&(out),sizeof(out))
static void suite(void);
int main(void)
{
    t64_crash_recovery_install();
    t64_status_init(LABEL,BUILD);
    debug_init_isviewer();
    debug_init_usblog();
    t64_status_update(&(t64_status_data){.phase="CPU donor"});
    *SP_STATUS=SP_WSTATUS_SET_HALT|SP_WSTATUS_CLEAR_INTR;
    tuple=profile();
    if (tuple==0x03071240u) suite(); else ++bad;
    unsigned start=ticks();
    const unsigned mask=SP_STATUS_DMA_BUSY|SP_STATUS_DMA_FULL|SP_STATUS_HALTED;
    while ((*SP_STATUS&mask)!=SP_STATUS_HALTED && ticks()-start<TICKS_FROM_MS(250)) {}
    unsigned drain=(*SP_STATUS&mask)==SP_STATUS_HALTED;
    start=ticks();
    while ((*PI_STATUS&3u) && ticks()-start<TICKS_FROM_MS(250)) {}
    const unsigned raw=*PI_STATUS;
    if (raw&7u) {
        ++bad;
        if (sc64aux_ready()) sc64aux_prepare_recovery_io();
        start=ticks();
        while ((*PI_STATUS&3u) && ticks()-start<TICKS_FROM_MS(250)) {}
        if (*PI_STATUS&7u) for (;;) {}
    }
    unsigned final=profile();
    bad+=!drain || final!=tuple || used!=CASES;
    if (drain)
        t64_status_update(&(t64_status_data){.phase="Done",.verification=bad?"FAIL":"PASS"});
    debugf(TAG ",BOOT,build=" BUILD ",aux=%u,boot=0x%08x,final=0x%08x,hz=46875000\n",
           (unsigned)sc64aux_ready(),tuple,final);
    for (unsigned i=0;i<used;++i) {
        unsigned *v=rows[i].count;
        debugf(TAG ",OP,id=%u,name=%s,word=0x%08x,cold=%u,t1=%u,t2=%u,t3=%u,t4=%u\n",
               i,rows[i].name,rows[i].witness,v[0],v[1],v[2],v[3],v[4]);
    }
    if (bad) debugf(TAG ",FAIL,cases=%u,bad=%u,drain=%u,pi=0x%08x\n",used,bad,drain,raw);
    else debugf(TAG ",END,cases=%u,runs=5,bad=0,drain=1\n",used);
    for (;;) { sc64aux_poll(); wait_ms(1); }
}
