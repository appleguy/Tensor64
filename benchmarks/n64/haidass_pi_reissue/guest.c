/* Actual libdragon queue plus the production ScaledGemv_Batch overlay.
 * No external I/O except two read-only ROM cuts in each bracket. */
#include <libdragon.h>
#include <rsp.h>
#include <rspq.h>
#include "layout.h"
#include "sdk/crash_recovery.h"
#include "sdk/common/t64_status.h"
#include "sdk/sc64aux.h"
#include "profile.inc"

DEFINE_RSP_UCODE(rsp_scaled_i4);
static uint32_t overlay;
static bool owned,saved_pi_irq;
static pipe_profile profile;
#include "recovery.inc"
#include "guard.inc"
#include "unpack.inc"

enum { FIRST=17675, STEP=2048, CLOSE=26880, BUDGET=175, MAX_POLLS=5 };
typedef struct {
    unsigned begin,len0,len1,prev,idle,first,last;
} pi_span;
typedef struct { unsigned target,stamp,end,pi,done; } probe;
typedef struct {
    pi_span pi[2];
    probe samples[MAX_POLLS];
    unsigned call,wb,queued,flush,done,output,wall1,moved,polls;
    pipe_profile state;
    unsigned window,restored,raw_bad,out_bad,pi_bad,carrier_bad,act_bad,guard_bad,ok;
} reading;
static reading cases[CASES];
static const char *const names[]={"held","split"};
static inline void *cached(unsigned addr){return (void *)(uintptr_t)(0x80000000u+addr);}

static void reserve(void)
{
    unsigned vi=*(volatile uint32_t *)0xa4400004u;
    if(get_memory_size()!=8388608 || !vi || vi>CURRENT-GUARD-320u*512u*4u)failure("memory");
    unsigned size=0x6f0000;
    void *lease=malloc_uncached_aligned(GUARD,size);
    if(!lease || PhysicalAddr(lease)>CURRENT-GUARD ||
       PhysicalAddr(lease)+size<UNPACK+896+GUARD)failure("lease");
}

/* The two payloads touch at NEXT. Verify all 57,792 immutable bytes
 * to the left of that boundary, with no invented padding in the ring. */
static void prepare(void)
{
    data_cache_hit_writeback_invalidate(cached(OUT),896);
    data_cache_hit_writeback_invalidate(cached(UNPACK),896);
    seed(CURRENT-GUARD,NULL,GUARD);
    seed(CURRENT,carrier,BYTES);
    seed(NEXT,NULL,BYTES+GUARD);
    seed(OUT-GUARD,NULL,GUARD+896+GUARD);
    seed(ACT-GUARD,NULL,GUARD);
    seed(SUMS+32,NULL,GUARD);
    seed(UNPACK-GUARD,NULL,GUARD+896+GUARD);
    memcpy(cached(ACT),activation[ROW],1024);
    memcpy(cached(SUMS),sums[ROW],32);
}

static void inspect(reading *v)
{
    v->raw_bad=diff(OUT,answers[ROW],896);
    const int32_t *out=cached(UNPACK);
    for(unsigned i=0;i<WORDS;i++)v->out_bad+=(uint32_t)out[i]!=expected(i);
    for(unsigned i=0;i<BYTES;i++)v->pi_bad+=unc(NEXT)[i]!=byte_at(i);
    v->carrier_bad=diff(CURRENT,carrier,BYTES);
    v->act_bad=diff(ACT,activation[ROW],1024)+diff(SUMS,sums[ROW],32);
    v->guard_bad=diff(CURRENT-GUARD,NULL,GUARD)+diff(NEXT+BYTES,NULL,GUARD)
                +diff(OUT-GUARD,NULL,GUARD)+diff(OUT+896,NULL,GUARD)
                +diff(ACT-GUARD,NULL,GUARD)+diff(SUMS+32,NULL,GUARD)
                +diff(UNPACK-GUARD,NULL,GUARD)+diff(UNPACK+896,NULL,GUARD);
    v->ok=v->restored && !(v->raw_bad|v->out_bad|v->pi_bad|v->carrier_bad|v->act_bad|v->guard_bad);
}

/* Count intervals use unsigned differences. prev is a conservative lower
 * endpoint, idle the end of the first successful observation. first is
 * diagnostic only and does not replace that explicit check. */
static __attribute__((noinline,noclone))
void issue(pi_span *s,const cut *q,bool clear)
{
    unsigned dest=q->dest,cart=0x10000000u+q->cart,len=q->size-1;
    s->begin=count_read();
    if(clear){
        *PI_STATUS=2;
        MEMORY_BARRIER();
    }
    *PI_DRAM_ADDR=dest;
    *PI_CART_ADDR=cart;
    MEMORY_BARRIER();
    s->len0=count_read();
    *PI_WR_LEN=len;
    MEMORY_BARRIER();
    s->len1=count_read();
    s->first=*PI_STATUS;
    if(s->first&4u)failure("pi_start");
    s->prev=s->len1;
}

static void drain(pi_span *s)
{
    for(;;){
        unsigned stamp=count_read();
        unsigned value=*PI_STATUS;
        unsigned end=count_read();
        if((value&4u)||end-s->begin>TICKS_FROM_MS(250))failure("pi_join");
        if(!(value&3u)){
            s->idle=end;
            s->last=value;
            return;
        }
        s->prev=stamp;
    }
}

/* One CPU inside the ordinary flush-to-return wait. Sample up to five
 * times. A late CPU or completed fence always returns to synchronous issue.
 * The existing RSPQ interrupt records the fence. It never starts the PI. */
static __attribute__((noinline,noclone))
void schedule_batch(reading *v,unsigned pool,bool sparse)
{
    pi_span *a=v->pi, *b=a+1;
    const cut *q=pieces[pool];
    bool joined=false;
    issue(a,q,false);
    v->call=count_read();
    data_cache_hit_writeback(cached(ACT),1024);
    data_cache_hit_writeback(cached(SUMS),32);
    v->wb=count_read();
    rspq_write(overlay,1,CURRENT,ACT,OUT,WORDS,SCALES,SUMS,8,0);
    rspq_syncpoint_t fence=rspq_syncpoint_new();
    v->queued=count_read();
    rspq_flush();
    v->flush=count_read();
    if(sparse){
        for(unsigned n=0;n<MAX_POLLS;n++){
            unsigned target=FIRST+n*STEP;
            unsigned stamp;
            do{stamp=count_read();}while(stamp-v->call<target);
            if(stamp-v->call>CLOSE-BUDGET)break;
            unsigned pi=*PI_STATUS;
            unsigned done=rspq_syncpoint_check(fence);
            unsigned end=count_read();
            v->samples[n]=(probe){target,stamp,end,pi,done};
            v->polls=n+1;
            if(pi&4u)failure("pi_sample");
            if(pi&3u){
                a->prev=stamp;
                if(done)break;
            }else{
                a->last=pi;
                a->idle=end;
                joined=true;
                if(!done && end-v->call<=CLOSE-111){
                    issue(b,q+1,true);
                    v->moved=1;
                }
                break;
            }
        }
    }
    while(!rspq_syncpoint_check(fence))
        if(count_read()-v->call>TICKS_FROM_MS(250))failure("batch_timeout");
    v->done=count_read();
    data_cache_hit_invalidate(cached(OUT),896);
    unpack_dots(cached(OUT),WORDS,cached(UNPACK));
    v->output=count_read();
    if(!joined)drain(a);
    if(!v->moved)issue(b,q+1,true);
    drain(b);
    *PI_STATUS=2;
    MEMORY_BARRIER();
    v->wall1=count_read();
}

static void measure(unsigned i)
{
    reading *v=cases+i;
    prepare();
    if(owned || !profile_pi_idle() || t64_pi_read()!=profile_boot)failure("pi_idle");
    profile=(pipe_profile){0};
    unsigned start=count_read();
    saved_pi_irq=(*(volatile uint32_t *)0xa430000cu&0x10u)!=0;
    set_PI_interrupt(0);
    owned=true;
    if(!pipe_profile_enter(&profile))failure("profile_enter");
    schedule_batch(v,i/GROUP,arms[i%GROUP]=='s');
    v->restored=restore_profile();
    v->window=count_read()-start;
    v->state=profile;
    if(!v->restored || v->window>TICKS_FROM_MS(250))failure("profile_return");
    inspect(v);
}

static void report(unsigned i)
{
    const reading *v=cases+i;
    const pipe_profile *p=&v->state;
    debugf("HPI,PROFILE,id=%u,mode=%s,boot=0x%08x,data=0x%08x,restored=0x%08x,fast_on=0x%08x,fast_end=0x%08x,fast_off=0x%08x,window=%u,ok=%u\n",
           i,pipe_profile_mode(),(unsigned)profile_boot,(unsigned)p->data,(unsigned)p->restored,
           (unsigned)p->fast_on,(unsigned)p->fast_end,(unsigned)p->fast_off,v->window,v->restored);
    debugf("HPI,CASE,id=%u,pool=%s,arm=%c,warmup=%u,moved=%u,polls=%u,wall0=%u,wall1=%u,wall=%u,work=%u,tail=%u\n",
           i,names[i/GROUP],arms[i%GROUP],i%GROUP<2,v->moved,v->polls,v->pi[0].begin,v->wall1,
           v->wall1-v->pi[0].begin,v->output-v->call,v->wall1-v->output);
    debugf("HPI,SP,id=%u,call=%u,wb=%u,queued=%u,flush=%u,done=%u,output=%u\n",
           i,v->call,v->wb,v->queued,v->flush,v->done,v->output);
    for(unsigned j=0;j<2;j++){
        const pi_span *s=v->pi+j;
        debugf("HPI,PI,id=%u,piece=%u,begin=%u,len0=%u,len1=%u,prev=%u,idle=%u,first=0x%08x,last=0x%08x\n",
               i,j,s->begin,s->len0,s->len1,s->prev,s->idle,s->first,s->last);
    }
    for(unsigned n=0;n<v->polls;n++){
        const probe *x=v->samples+n;
        debugf("HPI,POLL,id=%u,n=%u,target=%u,stamp=%u,end=%u,pi=0x%08x,done=%u\n",
               i,n,x->target,x->stamp,x->end,x->pi,x->done);
    }
    debugf("HPI,CHECK,id=%u,words=224,raw_bad=%u,out_bad=%u,pi_bad=%u,carrier_bad=%u,act_bad=%u,guard_bad=%u,ok=%u\n",
           i,v->raw_bad,v->out_bad,v->pi_bad,v->carrier_bad,v->act_bad,v->guard_bad,v->ok);
}

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("haidass_pi_reissue","hpi28r1");
    debug_init_isviewer();
    debug_init_usblog();
    t64_status_update(&(t64_status_data){.phase="Haidass PI"});
    rspq_init();
    overlay=rspq_overlay_register(&rsp_scaled_i4);
    if(!pipe_profile_init())failure("profile_init");
    debugf("HPI,BOOT,build=hpi28r1,memory=%u,schema=1,cases=28\n",(unsigned)get_memory_size());
    reserve();
    if(!data_ok())failure("oracle");
    debugf("HPI,PLAN,arms=%s,k=512,outputs=224,codes=%u,scales=%u,act=%u,sums=%u,out=%u,next=%u,bytes=%u\n",
           arms,CURRENT,SCALES,ACT,SUMS,OUT,NEXT,BYTES);
    for(unsigned j=0;j<2;j++)for(unsigned k=0;k<2;k++){
        const cut *q=pieces[j]+k;
        debugf("HPI,CUT,pool=%s,piece=%u,cart=%u,dest=%u,bytes=%u\n",
               names[j],k,q->cart,q->dest,q->size);
    }
    unsigned errors=0,restored=1;
    for(unsigned i=0;i<CASES;i++){
        measure(i);
        errors+=!cases[i].ok;
        restored&=cases[i].restored;
    }
    for(unsigned i=0;i<CASES;i++)report(i);
    t64_status_update(&(t64_status_data){.phase="Done",.verification=errors?"FAIL":"PASS"});
    debugf("HPI,END,mode=%s,cases=28,errors=%u,restored=%u\n",pipe_profile_mode(),errors,restored);
    hold();
}
/* sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.203 */
