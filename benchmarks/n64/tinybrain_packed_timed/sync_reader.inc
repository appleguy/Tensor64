/* Selected gate/up, the last eight head bands, a value matrix or down. */
#if EXPERT_CASE
enum { N=28, CAP=28672, WIDTH=64, COUNT=1792, TIMED_CASES=TRIM_CASE?8:4 };
static bool rsp_arm(unsigned k) { return TRIM_CASE ? k>=2 && k<=5 : k==1 || k==2; }
static bool variant(unsigned k) { return k==1 || k==3 || k==4 || k==6; }
static bool short_arm(unsigned k) { return SELECT_CASE || (TRIM_CASE && variant(k)); }
static unsigned rows_at(unsigned i) { (void)i; return WIDTH; }
static unsigned valid_at(unsigned i) { return i<16?28416:26880; }
static unsigned padded_at(unsigned i) { return i<16?28672:27136; }
static shape descriptor(unsigned i) { return (shape){"expert",64,i<16?3:2,1,i>=16}; }
static const uint8_t *produce(unsigned i)
{
    band=i;
    shape p=descriptor(i);
    make_fixture(p);
    repack(p);
    return trailers(p,i<16?TB_PK_Q4:TB_PK_Q6_HALF);
}
#elif VALUE_CASE
enum { N=4, CAP=52224, WIDTH=64, COUNT=256, TIMED_CASES=4 };
static unsigned rows_at(unsigned i) { (void)i; return WIDTH; }
static unsigned valid_at(unsigned i) { (void)i; return CAP; }
static unsigned padded_at(unsigned i) { (void)i; return CAP; }
#else
enum { N=DOWN_CASE?12:HEAD_CASE?8:16, CAP=DOWN_CASE?27136:HEAD_CASE?65536:28672,
       WIDTH=HEAD_CASE?104:64, COUNT=DOWN_CASE?768:HEAD_CASE?800:1024, TIMED_CASES=4 };
static unsigned rows_at(unsigned i) { return HEAD_CASE && i==7 ? 72 : WIDTH; }
static unsigned valid_at(unsigned i) { return rows_at(i)*(DOWN_CASE?420:HEAD_CASE?630:444); }
static unsigned padded_at(unsigned i) { return (valid_at(i)+511u)&~511u; }
static shape descriptor(unsigned i)
{
    return (shape){"band",rows_at(i),DOWN_CASE?2:3,1,HEAD_CASE||DOWN_CASE};
}
static const uint8_t *produce(unsigned i)
{
    band=i;
    shape p=descriptor(i);
    make_fixture(p);
    repack(p);
    return trailers(p,HEAD_CASE||DOWN_CASE?TB_PK_Q6_HALF:TB_PK_Q4);
}
#endif
#ifndef TB_PK_N64_CHECK
int main(void)
{
    static const uint8_t zeros[512];
    for (unsigned i=0;i<N;++i) {
        unsigned n=valid_at(i),pad=padded_at(i)-n;
        if (fwrite(produce(i),1,n,stdout)!=n || fwrite(zeros,1,pad,stdout)!=pad) return 1;
    }
    return fflush(stdout)!=0;
}
/* DEVICE */
#else
#include <rsp.h>
static bool compact,irq_saved,irq_enabled;
static unsigned used,boot_tuple,start,index_now;
static _Alignas(64) struct { uint32_t lo[16]; uint8_t data[CAP]; uint32_t hi[16]; } landing;
static struct { uint32_t lo[4]; float y[COUNT]; uint32_t hi[4]; } output;
static float ref[COUNT];
/* CLOCKS */
/* READER */
enum { IMAGE_BYTES=245781504 };
static struct {
    unsigned ready,drain,end,witness,best;
#if EXPERT_CASE
    unsigned gate_drain,gate_end,act,activated,down,mid,actword,diff,peak;
#endif
    band_time b[N];
} runs[TIMED_CASES];

static unsigned logical(unsigned i)
{
    if (EXPERT_CASE)
        return (i<8?58136+i*56:i<16?69038+(i-8)*56:42872+(i-16)*53)*512;
    unsigned sector=DOWN_CASE?42872+i*53:VALUE_CASE?42464+i*102:HEAD_CASE?39905+i*128:
                    (i<8?93772+i*56:104674+(i-8)*56);
    return sector*512;
}
static unsigned source(unsigned i)
{
    return 0x10081000u+(EXPERT_CASE && i>=16 ? 16*28672+(i-16)*27136 : i*CAP);
}
static void emit(void)
{
    for (unsigned k=0;k<used;++k) {
#if EXPERT_CASE
        bool trim=short_arm(k);
#if SELECT_CASE
        debugf("TBPT,CACHE,k=%u,selective=%u\n",k,(unsigned)variant(k));
#endif
        debugf("TBPT,ACT,k=%u,rsp=%u,gate_drain=%u,gate_end=%u,act=%u,activated=%u,down=%u,mid=%u,ax=0x%08x,diff=%u,peak=0x%08x\n",
               k,(unsigned)rsp_arm(k),runs[k].gate_drain,runs[k].gate_end,runs[k].act,runs[k].activated,
               runs[k].down,runs[k].mid,runs[k].actword,runs[k].diff,runs[k].peak);
#else
        bool trim=!VALUE_CASE && (k==1 || k==2);
#endif
        debugf("TBPT,RUN,k=%u,compact=%u,ready=%u,drain=%u,end=%u,best=%u,witness=0x%08x\n",
               k,(unsigned)trim,runs[k].ready,runs[k].drain,runs[k].end,runs[k].best,runs[k].witness);
        for (unsigned i=0;i<N;++i) {
            band_time *b=&runs[k].b[i];
            debugf("TBPT,BAND,k=%u,i=%u,offset=%u,src=0x%08x,dst=0x%08x,n=%u,prep=%u,issue=%u,post=%u,first=%u,last=%u,idle=%u,join=%u,enter=%u,leave=%u,release=%u,polls=%u,raw=%u,final=%u\n",
                   k,i,logical(i),source(i),(unsigned)PhysicalAddr(landing.data),trim?valid_at(i):padded_at(i),
                   b->prep,b->issue,b->post,b->first,b->last,b->idle,b->join,b->enter,b->leave,b->release,
                   b->polls,b->raw,b->final);
        }
    }
}
/* FINISH */

static void transfer_sync(unsigned i, unsigned n,band_time *b)
{
    b->prep=tbpt_count()-start;
#if SELECT_CASE
    /* Slot is dirty after poison. Acquire the entire maximum valid extent
     * on first use. Setup uses padded reads and always takes the full path.
     * After PI the CPU only reads incoming scale trailers. No CPU stores,
     * debug payload reads or alias owners until the post-window audit. */
    if (compact && i && variant(used)) {
        if (i<16) {
            for (unsigned t=0;t<24;++t)
                data_cache_hit_invalidate(landing.data+t*TB_PK_Q4_TILE+1152,32);
        } else {
            for (unsigned t=0;t<16;++t)
                data_cache_hit_invalidate(landing.data+t*TB_PK_Q6_TILE+1664,16);
        }
        MEMORY_BARRIER();
    } else
#endif
    data_cache_hit_writeback_invalidate(landing.data,n);
    b->issue=tbpt_count()-start;
    dma_read_raw_async(landing.data,source(i),n);
    b->post=tbpt_count()-start;
    observe(b,start);
    if (!(b->raw&1u)) finish_guest(1);
    join(b,start);
}
static int read_at_sync(uint32_t offset,void *buf,size_t n)
{
    unsigned i=index_now;
    if (i>=N || offset!=logical(i) || buf!=landing.data ||
        n!=(compact?valid_at(i):padded_at(i)) || (*PI_STATUS&7u)) return -1;
    transfer_sync(i,n,&runs[used].b[i]);
    return 0;
}

static bool project_clocked(struct tb_pk_sp *owner,const struct tb_pk_input *input,
                            const void *payload,size_t n,unsigned rows,float *dst)
{
    unsigned i=index_now;
    if (i>=N || owner!=&sp || input!=&prepared || payload!=landing.data ||
        n!=valid_at(i) || rows!=rows_at(i) || dst!=output.y+i*WIDTH) return false;
    band_time *b=&runs[used].b[i];
    if (!b->join) return false;
    b->enter=tbpt_count()-start;
    bool ok=HEAD_CASE ? tb_pk_project_q6_strip(owner,input,payload,n,rows,dst)
                      : tb_pk_project(owner,input,payload,n,rows,dst);
    b->leave=tbpt_count()-start;
    if (!ok || sp.failed ||
        (*SP_STATUS&(SP_STATUS_DMA_BUSY|SP_STATUS_DMA_FULL|SP_STATUS_HALTED))!=SP_STATUS_HALTED)
        return false;
    if (HEAD_CASE) {
        unsigned winner=runs[used].best;
        for (unsigned j=0;j<rows;++j)
            if (dst[j]>output.y[winner]) winner=i*WIDTH+j;
        runs[used].best=winner;
    }
    b->release=tbpt_count()-start;
    ++index_now;
    return true;
}
static bool drain_clocked(struct tb_pk_sp *owner)
{
#if EXPERT_CASE
    if (index_now==16) runs[used].gate_drain=tbpt_count()-start;
    else
#endif
    runs[used].drain=tbpt_count()-start;
    return tb_pk_drain(owner);
}
/* GATE */

#if EXPERT_CASE
/* EXPERT */
#else
static void setup(void)
{
    for (unsigned i=0;i<N;++i) {
        const uint8_t *packet=produce(i);
#if !VALUE_CASE
        reference(descriptor(i));
#endif
        memcpy(ref+i*WIDTH,expected,rows_at(i)*sizeof(float));
        band_time b={0};
        start=tbpt_count();
        transfer_sync(i,padded_at(i),&b);
        if ((*PI_STATUS&7u) || memcmp(landing.data,packet,valid_at(i))) finish_guest(1);
        for (unsigned j=valid_at(i);j<padded_at(i);++j)
            if (landing.data[j]) finish_guest(1);
    }
}

static void trial(unsigned k)
{
    compact=!VALUE_CASE && (k==1 || k==2);
    index_now=0;
    memset(&landing,0xa5,sizeof landing);
    memset(&output,0xa5,sizeof output);
    unsigned resets=sc64aux_pi_reset_count();
    if (sp.loaded || (*PI_STATUS&7u) || timing_tuple()!=boot_tuple) finish_guest(1);
    start=tbpt_count();
#if VALUE_CASE
    if (!tb_pk_prepare(&prepared,TB_PK_Q8_A12,value_vector,768)) finish_guest(1);
#else
    if (!tb_pk_prepare(&prepared,HEAD_CASE||DOWN_CASE?TB_PK_Q6_HALF:TB_PK_Q4,
                       inputs[0],DOWN_CASE?512:768)) finish_guest(1);
#endif
    runs[k].ready=tbpt_count()-start;
#if HEAD_CASE || VALUE_CASE || DOWN_CASE
    for (unsigned i=0;i<N;++i) {
        struct v8_band item;
        const void *payload;
        if (v8_lookup(0,DOWN_CASE?V8_DOWN:VALUE_CASE?V8_ATTN_V:V8_HEAD,0,
                      HEAD_CASE?31200+i*104:i*64,&item) ||
            item.format!=(VALUE_CASE?V8_Q8_V6R:V8_Q6_HALF) || item.cols!=(DOWN_CASE?512:768) ||
            v8_read_band(read_at_sync,0,IMAGE_BYTES,&item,landing.data,CAP,&payload) ||
            !project_clocked(&sp,&prepared,payload,item.valid_bytes,item.rows,output.y+i*WIDTH))
            finish_guest(1);
    }
    if (!drain_clocked(&sp)) finish_guest(1);
#else
    if (v8_gate_up_sync(read_at_sync,0,IMAGE_BYTES,1,3,&prepared,output.y,output.y+512,
                        512,landing.data,CAP,&sp,768)) finish_guest(1);
#endif
    runs[k].end=tbpt_count()-start;
    if (index_now!=N || sp.loaded || sp.failed || resets!=sc64aux_pi_reset_count() ||
        timing_tuple()!=boot_tuple || (*PI_STATUS&7u)) finish_guest(1);
    unsigned best=0;
    for (unsigned j=0;j<COUNT;++j) {
        if (!isfinite(output.y[j]) || bits(output.y[j])!=bits(ref[j])) finish_guest(1);
        runs[k].witness=runs[k].witness*33u+bits(output.y[j]);
        if (HEAD_CASE && ref[j]>ref[best]) best=j;
    }
    if (runs[k].best!=best) finish_guest(1);
    for (unsigned j=0;j<4;++j)
        if (output.lo[j]!=0xa5a5a5a5u || output.hi[j]!=0xa5a5a5a5u) finish_guest(1);
    for (unsigned j=0;j<16;++j)
        if (landing.lo[j]!=0xa5a5a5a5u || landing.hi[j]!=0xa5a5a5a5u) finish_guest(1);
    if (memcmp(landing.data,produce(N-1),valid_at(N-1))) finish_guest(1);
    ++used;
}
#endif
/* MAIN */
#endif
