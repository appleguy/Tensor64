/* Drive the real guest policy against invented completions. No timing
 * inference. Use the same byte oracle and guard against early PI writes. */
#include "layout.h"
#include <assert.h>
#include <stdlib.h>
typedef struct {unsigned unused;} pipe_profile;
typedef unsigned rspq_syncpoint_t;
enum { overlay=77 };
static unsigned dram,cart,len,io,clock_now,wire_start,wire_cost,sp_start,sp_cost;
static unsigned pool_id,requests_issued,piece0,flush_work;
static bool busy;
static unsigned *const PI_DRAM_ADDR=&dram;
static unsigned *const PI_CART_ADDR=&cart;
static unsigned *const PI_WR_LEN=&len;
#define PI_STATUS (&io)
#define MEMORY_BARRIER() barrier()
#define TICKS_FROM_MS(t) (46875u*(t))
static uint8_t delivered[BYTES];
static int32_t output_row[WORDS];
static uint16_t raw[2*WORDS];

static void failure(const char *s){fprintf(stderr,"branch failed %s\n",s);abort();}
static void barrier(void)
{
    if(io==2){assert(!busy);io=0;}
    if(len){
        assert(requests_issued<2 && !busy);
        const cut *q=&pieces[pool_id][requests_issued];
        assert(q->dest==dram && cart==0x10000000u+q->cart && len+1==q->size);
        wire_start=clock_now;
        wire_cost=requests_issued?32000:piece0;
        ++requests_issued;
        io=1;
        busy=true;
        len=0;
    }
}

static unsigned count_read(void)
{
    clock_now+=10;
    if(busy && clock_now-wire_start>=wire_cost){
        const cut *q=&pieces[pool_id][requests_issued-1];
        for(unsigned i=0;i<q->size;i++)delivered[i+q->dest-NEXT]=byte_at(i+q->dest-NEXT);
        busy=false;
        io=8;
    }
    return clock_now;
}
static void *cached(unsigned addr)
{
    if(addr==ACT)return activation[ROW];
    if(addr==SUMS)return sums[ROW];
    if(addr==OUT)return raw;
    assert(addr==UNPACK);
    return output_row;
}
static void data_cache_hit_writeback(void *p,unsigned n)
{
    assert((p==activation[ROW] && n==1024) || (p==sums[ROW] && n==32));
}
static void data_cache_hit_invalidate(void *p,unsigned n)
{
    assert(p==raw && n==896 && clock_now-sp_start>=sp_cost);
    /* Issue the RSP's big-endian planar words to the host's native u16 loads. */
    for(unsigned i=0;i<2*WORDS;i++)raw[i]=u16(answers[ROW]+2*i);
}
static void rspq_write(unsigned o,unsigned cmd,unsigned w,unsigned a,unsigned out,
                       unsigned rows,unsigned scales,unsigned sums_base,unsigned g,unsigned flags)
{
    assert(o==overlay && cmd==1 && w==CURRENT && a==ACT && out==OUT && rows==WORDS);
    assert(scales==SCALES && sums_base==SUMS && g==8 && !flags);
}
static unsigned rspq_syncpoint_new(void){return 3;}
static void rspq_flush(void){clock_now+=flush_work;sp_start=clock_now;}
static bool rspq_syncpoint_check(unsigned fence){assert(fence==3);return clock_now-sp_start>=sp_cost;}
#include "unpack.inc"
#include "types.inc"
#include "policy.inc"

static void trial(unsigned pool,bool sparse,unsigned read_cost,unsigned sp,unsigned flush,
                  unsigned moved,unsigned polls)
{
    pool_id=pool;
    piece0=read_cost;
    sp_cost=sp;
    flush_work=flush;
    requests_issued=0;
    clock_now=UINT32_MAX-18000;
    memset(delivered,0,sizeof delivered);
    reading v={0};
    schedule_batch(&v,pool,sparse);
    if(busy || requests_issued!=2 || v.moved!=moved || v.polls!=polls){
        fprintf(stderr,"pool=%u,sparse=%u,read=%u,sp=%u,flush=%u,moved=%u,polls=%u,busy=%u,issued=%u\n",
                pool,sparse,read_cost,sp,flush,v.moved,v.polls,busy,requests_issued);
        exit(2);
    }
    assert(v.pi[1].begin-v.pi[0].idle<100000 && v.wall1-v.pi[0].begin<160000);
    assert((v.pi[1].begin-v.call<v.done-v.call)==!!moved);
    for(unsigned i=0;i<BYTES;i++)assert(delivered[i]==byte_at(i));
    for(unsigned i=0;i<WORDS;i++)assert((uint32_t)output_row[i]==expected(i));
}

int main(void)
{
    assert(data_ok() && arms[0]=='c');
    for(unsigned p=0;p<2;p++){
        unsigned cost=p?23417:16796;
        trial(p,false,cost,44000,0,0,0);
        trial(p,true,cost,44000,0,1,p?4:1);
        trial(p,true,55000,44000,0,0,5);
        trial(p,true,14000,12500,0,0,1);
        trial(p,true,cost,44000,30000,0,0);
    }
    puts("HPI,BRANCH,synthetic=10,moved=2,wrap=10,errors=0");
    return 0;
}
/* sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.203 */
