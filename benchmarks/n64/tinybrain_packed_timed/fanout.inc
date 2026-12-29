#else
#include <rsp.h>
enum { D=768, HIDDEN=512, EVENTS=2*N, LENGTH=REACQUIRE?28416:28672 };
static bool compact=REACQUIRE,irq_saved,irq_enabled,shared,selective;
static unsigned used,boot_tuple,start,event;
static _Alignas(64) struct { uint32_t lo[16]; uint8_t data[CAP]; uint32_t hi[16]; } landing;
static struct position {
    unsigned lo[4];
    struct { float gate[HIDDEN],up[HIDDEN]; } ffn;
    unsigned hi[4];
} outputs[2];
static float vector[2][D],ref[2][N][64];
static struct tb_pk_input packed_gate_input[2];
/* CLOCKS */
/* READER */
static struct {
    unsigned one,ready,begin,finish,drain,end,witness[2];
    band_time t[EVENTS];
} runs[TIMED_CASES];
static unsigned logical(unsigned i) { return (i<8?93772+i*56:104674+(i-8)*56)*512; }
static unsigned source(unsigned i) { return 0x10081000u+i*CAP; }
static bool variant(unsigned k) { return k==1 || k==2; }
static unsigned band_at(unsigned j,bool share)
{
    return POSITION_CONTROL && !share ? j%N : j/2;
}
static void emit(void)
{
    for (unsigned k=0;k<used;++k) {
        debugf("TBPT,RUN,k=%u,shared=%u,selective=%u,one=%u,ready=%u,begin=%u,finish=%u,drain=%u,end=%u,x=0x%08x,y=0x%08x\n",
               k,(unsigned)(REACQUIRE||variant(k)),(unsigned)(REACQUIRE&&variant(k)),
               runs[k].one,runs[k].ready,runs[k].begin,runs[k].finish,runs[k].drain,runs[k].end,
               runs[k].witness[0],runs[k].witness[1]);
        for (unsigned j=0;j<EVENTS;++j) {
            band_time *b=&runs[k].t[j];
            if (b->join)
                debugf("TBPT,PI,k=%u,j=%u,offset=%u,src=0x%08x,dst=0x%08x,n=%u,prep=%u,issue=%u,post=%u,first=%u,last=%u,idle=%u,join=%u,polls=%u,raw=%u,final=%u\n",
                       k,j,logical(band_at(j,variant(k))),source(band_at(j,variant(k))),
                       (unsigned)PhysicalAddr(landing.data),LENGTH,
                       b->prep,b->issue,b->post,b->first,b->last,b->idle,b->join,b->polls,b->raw,b->final);
            debugf("TBPT,USE,k=%u,j=%u,enter=%u,leave=%u,release=%u\n",
                   k,j,b->enter,b->leave,b->release);
        }
    }
}
/* FINISH */

static void read_slot(unsigned i,unsigned n,band_time *b)
{
    b->prep=tbpt_count()-start;
    if (selective && i!=0 && i!=8) {
        for (unsigned t=0;t<24;++t)
            data_cache_hit_invalidate(landing.data+t*TB_PK_Q4_TILE+1152,32);
        MEMORY_BARRIER();
    } else data_cache_hit_writeback_invalidate(landing.data,n);
    b->issue=tbpt_count()-start;
    dma_read_raw_async(landing.data,source(i),n);
    b->post=tbpt_count()-start;
    observe(b,start);
    if (!(b->raw&1u)) finish_guest(1);
    join(b,start);
}
static int packed_reader(uint32_t offset,void *dst,size_t n)
{
    unsigned i=band_at(event,shared);
    if (event>=EVENTS || (shared && event%2) || dst!=landing.data ||
        offset!=logical(i) || n!=LENGTH || (*PI_STATUS&7u)) return -1;
    band_time *b=&runs[used].t[event];
    if (b->join) return -1;
    read_slot(i,n,b);
    return 0;
}
static bool clock_project(struct tb_pk_sp *owner,const struct tb_pk_input *input,
                          const void *payload,size_t n,unsigned rows,float *dst)
{
    unsigned i=band_at(event,shared),token=POSITION_CONTROL&&!shared ? event/N : event%2;
    if (event>=EVENTS || owner!=&sp || input!=&packed_gate_input[token] ||
        payload!=landing.data || n!=28416 || rows!=64 ||
        dst!=(i<8?outputs[token].ffn.gate:outputs[token].ffn.up)+64*(i%8) ||
        !runs[used].t[shared?2*i:event].join) return false;
    band_time *b=&runs[used].t[event];
    b->enter=tbpt_count()-start;
    bool ok=tb_pk_project(owner,input,payload,n,rows,dst);
    b->leave=tbpt_count()-start;
    if (!ok || sp.failed ||
        (*SP_STATUS&(SP_STATUS_DMA_BUSY|SP_STATUS_DMA_FULL|SP_STATUS_HALTED))!=SP_STATUS_HALTED)
        return false;
    b->release=tbpt_count()-start;
    ++event;
    return true;
}
static void legacy_write(void)
{
    /* Model an intervening cached buffer writer, with no DMA or extra flush. */
    if (event!=16 || (*PI_STATUS&7u)) finish_guest(1);
    runs[used].begin=tbpt_count()-start;
    volatile uint8_t *p=landing.data;
    for (unsigned j=0;j<LENGTH;++j) p[j]=(uint8_t)(j^0x5a);
    MEMORY_BARRIER();
    runs[used].finish=tbpt_count()-start;
}

#define buffer landing.data
#define packed_sp sp
#define fail(reason) (-1)
static int project_batch(unsigned first,int n)
{
    const unsigned packed_base=0,packed_size=245781504,layer=1,e=3;
    const int token_index[2]={(int)first,1};
    struct position *active[2]={outputs+first,outputs+1};
    /* GATE */
    return 0;
}
#undef fail
#undef packed_sp
#undef buffer

static void setup(void)
{
    for (unsigned i=0;i<N;++i) {
        const uint8_t *packet=produce(i);
        if (!i) {
            memcpy(vector[0],inputs,sizeof vector[0]);
            for (unsigned j=0;j<D;++j) vector[1][j]=vector[0][(j*13+71)%D];
        }
        for (unsigned t=0;t<2;++t) {
            memcpy(inputs,vector[t],sizeof vector[t]);
            reference(descriptor(i));
            memcpy(ref[t][i],expected,sizeof ref[t][i]);
        }
        band_time b={0};
        start=tbpt_count();
        read_slot(i,CAP,&b);
        if ((*PI_STATUS&7u) || memcmp(landing.data,packet,28416)) finish_guest(1);
        for (unsigned j=28416;j<CAP;++j) if (landing.data[j]) finish_guest(1);
    }
}
static void trial(unsigned k)
{
    shared=REACQUIRE||variant(k);
    selective=REACQUIRE&&variant(k);
    event=0;
    memset(&landing,0xa5,sizeof landing);
    memset(outputs,0xa5,sizeof outputs);
    if (sp.loaded || (*PI_STATUS&7u) || timing_tuple()!=boot_tuple) finish_guest(1);
    unsigned resets=sc64aux_pi_reset_count();
    start=tbpt_count();
    if (!tb_pk_prepare(&packed_gate_input[0],TB_PK_Q4,vector[0],D)) finish_guest(1);
    runs[k].one=tbpt_count()-start;
    if (!tb_pk_prepare(&packed_gate_input[1],TB_PK_Q4,vector[1],D)) finish_guest(1);
    runs[k].ready=tbpt_count()-start;
    if (POSITION_CONTROL && !shared) {
        if (project_batch(0,1)) finish_guest(1);
        runs[k].begin=runs[k].drain;
        runs[k].finish=tbpt_count()-start;
        if (sp.loaded || sp.failed || event!=N || (*PI_STATUS&7u)) finish_guest(1);
        if (project_batch(1,1)) finish_guest(1);
    } else if (project_batch(0,2)) finish_guest(1);
    runs[k].end=tbpt_count()-start;
    if (event!=EVENTS || sp.loaded || sp.failed || timing_tuple()!=boot_tuple ||
        resets!=sc64aux_pi_reset_count() || (*PI_STATUS&7u)) finish_guest(1);
    data_cache_hit_invalidate(landing.data,LENGTH);
    MEMORY_BARRIER();
    if (memcmp(landing.data,produce(N-1),28416)) finish_guest(1);
    for (unsigned t=0;t<2;++t) {
        for (unsigned i=0;i<N;++i) for (unsigned j=0;j<64;++j) {
            float v=(i<8?outputs[t].ffn.gate:outputs[t].ffn.up)[64*(i%8)+j];
            if (!isfinite(v) || bits(v)!=bits(ref[t][i][j])) finish_guest(1);
            runs[k].witness[t]=runs[k].witness[t]*33u+bits(v);
        }
        for (unsigned j=0;j<4;++j)
            if (outputs[t].lo[j]!=0xa5a5a5a5u || outputs[t].hi[j]!=0xa5a5a5a5u) finish_guest(1);
    }
    if (runs[k].witness[0]==runs[k].witness[1]) finish_guest(1);
    for (unsigned j=0;j<16;++j)
        if (landing.lo[j]!=0xa5a5a5a5u || landing.hi[j]!=0xa5a5a5a5u) finish_guest(1);
    ++used;
}
/* MAIN */
#endif
