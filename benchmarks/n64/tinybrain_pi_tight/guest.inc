/* Same two physical RDRAM bands as the linked TBTP. The source is an
 * immutable page under HW custody. No SD command or cart write. */
#include <unistd.h>
enum { FIRST=0x2ce240, SECOND=0x2e7cc0, GUARD=64, BAND=104960,
       END=SECOND+2*GUARD+BAND, LIMIT=250 };
_Static_assert(SECOND-FIRST==BAND+2*GUARD,"landing stride");
static _Alignas(64) uint32_t reference[2][BAND/4];
static unsigned lengths[2];

/* Ares has no expansion SDRAM behind the 256 KiB guest ROM. An emulator
 * exercises the same destination, width and guards on two backed windows.
 * Physical receipts require AUX and the original cart addresses. */
static unsigned source(unsigned page)
{
    return sc64aux_ready() ? 0x12000200u+(page<<17) : 0x10001000u+page*0x1a000;
}

static void reserve(void)
{
    void *origin=sbrk(0);
    const unsigned vi=*(volatile uint32_t *)0xa4400004u;
    if (origin==(void *)-1 || get_memory_size()!=8388608 || !vi ||
        vi+320u*512u*4u>FIRST || PhysicalAddr(origin)>FIRST ||
        sbrk((intptr_t)(END-PhysicalAddr(origin)))!=origin || PhysicalAddr(sbrk(0))!=END)
        fail("lease");
    data_cache_hit_writeback_invalidate((void *)(0x80000000u+FIRST),END-FIRST);
    for (unsigned i=0;i<CASES;++i) {
        const job *p=&jobs[i];
        const unsigned page=p->src==0x12020200;
        const unsigned base=p->dst>=SECOND ? SECOND : FIRST;
        if (p->src!=0x12000200u+(page<<17) || p->dst<base+GUARD ||
            p->dst+GUARD+p->bytes>base+BAND+2*GUARD ||
            (p->dst|p->bytes)&15 || !p->bytes || p->bytes>BAND)
            fail("geometry");
        if (lengths[page]<p->bytes) lengths[page]=p->bytes;
    }
}

typedef struct {
    unsigned begin, posted, first, last, idle, joined, polls, initial, final;
} stamps;

static __attribute__((noinline,noclone)) stamps measure(uint32_t *dst, unsigned src, unsigned n)
{
    stamps t={0};
    data_cache_hit_writeback_invalidate(dst,n);
    disable_interrupts();
    t.begin=count();
    dma_read_raw_async(dst,src,n);
    t.posted=count();
    enable_interrupts();
    do {
        const unsigned before=count();
        const unsigned raw=*PI_STATUS;
        const unsigned after=count();
        if (!t.polls++) {
            t.initial=raw;
            t.first=before;
        }
        if (raw&4u)
            fail("pi_error");
        if (after-t.begin>TICKS_FROM_MS(LIMIT))
            fail("pi_timeout");
        if (!(raw&3u)) {
            t.idle=after;
            t.final=raw;
            break;
        }
        if (raw&1u)
            t.last=before;
    } while (true);
    *PI_STATUS=2;
    MEMORY_BARRIER();
    t.joined=count();
    return t;
}

static void oracle(unsigned page)
{
    unsigned n=lengths[page];
    if (!n) return;
    unsigned src=source(page);
    open_profile();
    measure(reference[page],src,n);
    close_profile();
    /* Independent PIO samples, outside every timed window. */
    for (unsigned j=0;j<n/4;j+=128)
        if (io_read(src+j*4)!=reference[page][j])
            fail("source");
    if (io_read(src+n-4)!=reference[page][n/4-1])
        fail("last_word");
}

static void run(unsigned id, unsigned index)
{
    const job *p=&jobs[index];
    uint32_t *dst=(uint32_t *)(0x80000000u|p->dst);
    const unsigned page=p->src==0x12020200;
    const uint32_t *ref=reference[page];
    const unsigned src=source(page);
    const unsigned n=p->bytes/4;
    for (unsigned j=0;j<n;++j) dst[j]=~ref[j];
    memset(dst-GUARD/4,0xa5,GUARD);
    memset(dst+n,0xa5,GUARD);
    data_cache_hit_writeback_invalidate(dst-GUARD/4,p->bytes+2*GUARD);
    open_profile();
    const stamps t=measure(dst,src,p->bytes);
    const bool ok=close_profile();
    unsigned bad=0,guard=0;
    for (unsigned j=0;j<n;++j) bad+=dst[j]!=ref[j];
    for (unsigned j=0;j<GUARD/4;++j) {
        guard+=dst[(int)j-GUARD/4]!=0xa5a5a5a5;
        guard+=dst[n+j]!=0xa5a5a5a5;
    }
    emit_profile(id,ok);
    debugf(PREFIX "CASE,id=%u,index=%u,src=0x%08x,dst=0x%08x,bytes=%u,polls=%u,initial=%u,final=%u,bad=%u,guards=%u\n",
           id,index,src,p->dst,p->bytes,t.polls,t.initial,t.final,bad,guard);
    debugf(PREFIX "TIME,id=%u,begin=%u,posted=%u,first=%u,last=%u,idle=%u,joined=%u\n",
           id,t.begin,t.posted,t.first,t.last,t.idle,t.joined);
    if (guard || bad || !ok || !(t.initial&1u))
        fail("witness");
}

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("tinybrain_pi_tight","v6pt28");
    debug_init_isviewer();
    debug_init_usblog();
    t64_status_update(&(t64_status_data){.phase="Tight PI"});
    *SP_STATUS=SP_WSTATUS_SET_HALT|SP_WSTATUS_CLEAR_INTR;
    reserve();
    if (!pipe_profile_init() || profile_boot!=0x03071240u)
        fail("profile");
    debugf(PREFIX "BOOT,build=v6pt28,schema=1,memory=8388608,shapes=%u,cases=%u\n",
           CASES,2*CASES);
    oracle(0);
    oracle(1);
    for (unsigned i=0;i<2*CASES;++i)
        run(i,i<CASES ? i : 2*CASES-1-i);
    t64_status_update(&(t64_status_data){.phase="Done",.verification="PASS"});
    debugf(PREFIX "END,mode=%s,cases=%u,errors=0,restored=%u\n",
           pipe_profile_mode(),2*CASES,all_restored);
    hold();
}
