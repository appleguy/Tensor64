#else
#include <rsp.h>
enum { D=768, VALID=28416 };
static bool compact=true, irq_saved,irq_enabled;
static unsigned used,boot_tuple,start;
static _Alignas(64) struct { uint32_t lo[16]; uint8_t data[CAP]; uint32_t hi[16]; } slots[2];
_Static_assert(sizeof slots <= 128*24*34+512,"fit the exclusive reader buffer");
static struct {
    unsigned lo[4];
    float gate[64],up[512];
    unsigned hi[4];
} out[2];
static float vector[2][D],ref[2][N][64];
static struct tb_pk_input packed_gate_input[2];
/* CLOCKS */
/* READER */
/* GATE */
typedef struct {
    band_time pi;
    unsigned lookup,resume,enter[2],leave[2],released,begin,end;
} step;
static struct {
    unsigned one,ready,drain,end,witness[2];
    step t[N];
} runs[TIMED_CASES];
static bool variant(unsigned k) { return k==1 || k==2; }
static bool early(unsigned k) { return LEASE || variant(k); }
static unsigned landing_index(unsigned k,unsigned j) { return early(k)?j%2:0; }
static unsigned logical(unsigned i) { return (i<8?93324+i*56:104226+(i-8)*56)*512; }
static unsigned source(unsigned i) { return 0x10081000u+i*CAP; }

static void emit(void)
{
    for (unsigned k=0;k<used;++k) {
        debugf("TBPT,RUN,k=%u,early=%u,selective=%u,one=%u,ready=%u,drain=%u,end=%u,x=0x%08x,y=0x%08x\n",
               k,(unsigned)early(k),(unsigned)(LEASE&&variant(k)),runs[k].one,runs[k].ready,
               runs[k].drain,runs[k].end,runs[k].witness[0],runs[k].witness[1]);
        for (unsigned j=0;j<N;++j) {
            step *s=&runs[k].t[j];
            band_time *b=&s->pi;
            unsigned i=schedule[1][j];
            debugf("TBPT,PI,k=%u,j=%u,offset=%u,src=0x%08x,dst=0x%08x,n=%u,lookup=%u,prep=%u,issue=%u,post=%u,first=%u,resume=%u,last=%u,idle=%u,join=%u,polls=%u,raw=%u,final=%u\n",
                   k,j,logical(i),source(i),(unsigned)PhysicalAddr(slots[landing_index(k,j)].data),VALID,
                   s->lookup,b->prep,b->issue,b->post,b->first,s->resume,b->last,b->idle,b->join,
                   b->polls,b->raw,b->final);
            debugf("TBPT,USE,k=%u,j=%u,a=%u,b=%u,c=%u,d=%u,release=%u,begin=%u,end=%u\n",
                   k,j,s->enter[0],s->leave[0],s->enter[1],s->leave[1],s->released,s->begin,s->end);
        }
    }
}
/* FINISH */

static void setup(void)
{
    for (unsigned i=0;i<N;++i) {
        const uint8_t *packet=produce(i);
/* ORACLE */
        band_time audit={0};
        uint8_t *dst=slots[0].data;
        if (*PI_STATUS&7u) finish_guest(1);
        start=tbpt_count();
        data_cache_hit_writeback_invalidate(dst,CAP);
        dma_read_raw_async(dst,source(i),CAP);
        audit.post=tbpt_count()-start;
        observe(&audit,start);
        join(&audit,start);
        if ((*PI_STATUS&7u) || memcmp(dst,packet,VALID)) finish_guest(1);
        for (unsigned j=VALID;j<CAP;++j) if (dst[j]) finish_guest(1);
    }
    for (unsigned t=0;t<2;++t)
        for (unsigned i=0;i<8;++i) activate_rows(ref[t][i],ref[t][8+i],64);
}

/* Validate the full backing extent before posting the valid PI prefix.
 * The pointer is private until join, never returned to a synchronous reader. */
static void post(unsigned j)
{
    step *s=&runs[used].t[j];
    band_time *b=&s->pi;
    s->lookup=tbpt_count()-start;
    unsigned i=schedule[1][j];
    struct v8_band band;
    if ((*PI_STATUS&7u) || v8_lookup(1,i<8?V8_GATE:V8_UP,2,64*(i%8),&band) ||
        band.format!=V8_Q4 || band.cols!=D || band.rows!=64 ||
        band.payload_in_sector || band.valid_bytes!=VALID || band.padded_bytes!=CAP ||
        (uint64_t)band.sector*512!=logical(i) || logical(i)+CAP>245781504)
        finish_guest(1);
    uint8_t *dst=slots[landing_index(used,j)].data;
    b->prep=tbpt_count()-start;
    if (LEASE && variant(used) && j>=2) {
        /* After first acquisition, the CPU only reads Q4 trailer lines.
         * Whole-packet audit waits until this exclusive lease ends. */
        for (unsigned a=0;a<24;++a)
            data_cache_hit_invalidate(dst+a*TB_PK_Q4_TILE+1152,32);
        MEMORY_BARRIER();
    } else data_cache_hit_writeback_invalidate(dst,VALID);
    b->issue=tbpt_count()-start;
    dma_read_raw_async(dst,source(i),VALID);
    b->post=tbpt_count()-start;
    observe(b,start);
    if (!(b->raw&1u)) finish_guest(1);
}

static void trial(unsigned k)
{
    memset(slots,0xa5,sizeof slots);
    memset(out,0xa5,sizeof out);
    if (sp.loaded || (*PI_STATUS&7u) || timing_tuple()!=boot_tuple) finish_guest(1);
    unsigned resets=sc64aux_pi_reset_count();
    start=tbpt_count();
    if (!tb_pk_prepare(&packed_gate_input[0],TB_PK_Q4,vector[0],D)) finish_guest(1);
    runs[k].one=tbpt_count()-start;
    if (!tb_pk_prepare(&packed_gate_input[1],TB_PK_Q4,vector[1],D)) finish_guest(1);
    runs[k].ready=tbpt_count()-start;
    post(0);
    for (unsigned j=0;j<N;++j) {
        step *s=&runs[k].t[j];
        s->resume=tbpt_count()-start;
        join(&s->pi,start);
        if (early(k) && j+1<N) post(j+1);
        const void *payload=slots[landing_index(k,j)].data;
        for (unsigned t=0;t<2;++t) {
            float *dst=(j&1)?out[t].up+64*(j/2):out[t].gate;
            s->enter[t]=tbpt_count()-start;
            bool ok=tb_pk_project(&sp,&packed_gate_input[t],payload,VALID,64,dst);
            s->leave[t]=tbpt_count()-start;
            if (!ok || sp.failed ||
                (*SP_STATUS&(SP_STATUS_DMA_BUSY|SP_STATUS_DMA_FULL|SP_STATUS_HALTED))!=SP_STATUS_HALTED)
                finish_guest(1);
        }
        s->released=tbpt_count()-start;
        if (j&1) {
            s->begin=tbpt_count()-start;
            for (unsigned t=0;t<2;++t) activate_rows(out[t].gate,out[t].up+64*(j/2),64);
            s->end=tbpt_count()-start;
        }
        if (!early(k) && j+1<N) post(j+1);
    }
    runs[k].drain=tbpt_count()-start;
    if (!tb_pk_drain(&sp)) finish_guest(1);
    runs[k].end=tbpt_count()-start;
    if (sp.loaded || sp.failed || timing_tuple()!=boot_tuple || (*PI_STATUS&7u) ||
        resets!=sc64aux_pi_reset_count()) finish_guest(1);
    for (unsigned t=0;t<2;++t) {
        for (unsigned j=0;j<512;++j) {
            float v=out[t].up[j];
            if (!isfinite(v) || bits(v)!=bits(ref[t][8+j/64][j%64])) finish_guest(1);
            runs[k].witness[t]=runs[k].witness[t]*33u+bits(v);
        }
        if (memcmp(out[t].gate,ref[t][7],256)) finish_guest(1);
        for (unsigned a=0;a<4;++a)
            if (out[t].lo[a]!=0xa5a5a5a5u || out[t].hi[a]!=0xa5a5a5a5u) finish_guest(1);
        if (early(k) || !t) {
            data_cache_hit_invalidate(slots[t].data,VALID);
            MEMORY_BARRIER();
            if (memcmp(slots[t].data,produce(early(k)&&!t?7:15),VALID)) finish_guest(1);
        }
        for (unsigned a=early(k)||!t?VALID:0;a<CAP;++a)
            if (slots[t].data[a]!=0xa5) finish_guest(1);
        for (unsigned a=0;a<16;++a)
            if (slots[t].lo[a]!=0xa5a5a5a5u || slots[t].hi[a]!=0xa5a5a5a5u) finish_guest(1);
    }
    ++used;
}
/* MAIN */
#endif
