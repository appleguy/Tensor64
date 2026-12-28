#include <libdragon.h>
#include <rsp.h>
#include "fixture.h"
#include "sdk/crash_recovery.h"
#include "sdk/common/t64_status.h"
#include "sdk/sc64aux.h"

#define SYMBOL(tag) extern const uint8_t tag##_start[], tag##_end[]
SYMBOL(wa); SYMBOL(wb); SYMBOL(ma); SYMBOL(mb); SYMBOL(la); SYMBOL(lb);
#define IMAGE(tag) {tag##_start,tag##_end}
typedef struct {const uint8_t *start,*end;} program;
static const program images[SHAPES][2]={
    {IMAGE(wa),IMAGE(wb)},{IMAGE(ma),IMAGE(mb)},{IMAGE(la),IMAGE(lb)}
};
static const char sequence[]="ababbabaab";
enum { HEADER=544,DMA_MASK=SP_STATUS_DMA_BUSY|SP_STATUS_DMA_FULL,
       FINISHED=SP_STATUS_HALTED|SP_STATUS_BROKE };
typedef struct {
    unsigned setup0,setup1,sp0,issued,sp1,pi0,pi1,sp_before,sp_after,bytes;
    unsigned out_bad,carrier_bad,guard_bad,act_bad,dmem_bad,imem_bad,ok;
} observation;
static observation samples[SHAPES*PER_SHAPE];
static _Alignas(16) uint8_t dmem[4096];

static void hold(void) __attribute__((noreturn));
static void hold(void){for(;;){sc64aux_poll(); wait_ms(10);}}
static void failure(const char *reason) __attribute__((noreturn));
static void failure(const char *reason)
{
    *SP_STATUS=SP_WSTATUS_SET_HALT|SP_WSTATUS_CLEAR_INTR;
    MEMORY_BARRIER();
    debugf("HAF,FAIL,reason=%s\n",reason);
    hold();
}
static inline volatile uint8_t *unc(unsigned addr){
    return (volatile uint8_t *)(uintptr_t)(0xa0000000u|addr);
}
#include "count.inc"
#include "io.inc"
#include "upload.inc"
#include "execute.inc"

static void reserve(void)
{
    unsigned vi=*(volatile uint32_t *)0xa4400004u;
    if(get_memory_size()!=8388608 || !vi || vi>LOW-320u*512u*4u)failure("memory");
    const unsigned size=0x6f0000;
    void *lease=malloc_uncached_aligned(GUARD,size);
    if(!lease || PhysicalAddr(lease)>LOW || PhysicalAddr(lease)+size<HIGH)failure("lease");
}

/* CPU seeding is outside all counters. The 1664-wide input, its 104 sum
   bytes, an eight-byte canary and the 256-byte output are contiguous. */
static void prepare(const geometry *g)
{
    seed(g->base-GUARD,NULL,GUARD);
    seed(g->base,carrier,payload(g));
    seed(g->base+payload(g),NULL,GUARD);
    for(unsigned p=0;p<ROWS;p++){
        unsigned d=p*PITCH,act=ACT0+d,sum=sum0(g)+d,out=g->out0+d;
        seed(act-GUARD,NULL,GUARD);
        seed(act,activation[p],128*g->groups);
        seed(sum,sums[p],4*g->groups);
        if(g->groups==26){
            if(sum+104+8!=out)failure("gap");
            seed(sum+104,NULL,8);
        }else{
            if(out+g->strips*128+2*GUARD>act)failure("alias");
            seed(sum+32,NULL,GUARD);
            seed(out-GUARD,NULL,GUARD);
        }
        seed(out,NULL,g->strips*128+GUARD);
    }
    MEMORY_BARRIER();
    for(unsigned i=0;i<HEADER;i+=4)put32(dmem+i,*(volatile uint32_t *)(0xa4000000u+i));
    memset(dmem+HEADER,0xa5,4096-HEADER);
    const unsigned c[]={15,4096,256,16,0,0,0,0};
    for(unsigned i=0;i<8;i++)put16(dmem+0xfc0+2*i,c[i]);
    put32(dmem+0xfd8,g->base);put32(dmem+0xfdc,ACT0);
    put32(dmem+0xfe0,sum0(g));put32(dmem+0xfe4,g->out0);
    data_cache_hit_writeback(dmem,sizeof dmem);
}

static void inspect(const geometry *g,const program *image,observation *o)
{
    unsigned n=g->strips,k=g->groups,last=n*k-1;
    o->carrier_bad=diff(g->base,carrier,payload(g));
    o->guard_bad=diff(g->base-GUARD,NULL,GUARD)+diff(g->base+payload(g),NULL,GUARD);
    for(unsigned p=0;p<ROWS;p++){
        unsigned d=p*PITCH,act=ACT0+d,sum=sum0(g)+d,out=g->out0+d;
        o->out_bad+=diff(out,answers[p],n*128);
        o->act_bad+=diff(act,activation[p],128*k)+diff(sum,sums[p],4*k);
        o->guard_bad+=diff(act-GUARD,NULL,GUARD)+diff(out+n*128,NULL,GUARD);
        o->guard_bad+=k==26 ? diff(sum+104,NULL,8)
                            : diff(sum+32,NULL,GUARD)+diff(out-GUARD,NULL,GUARD);
        memcpy(dmem+0xa20+p*128,activation[p]+128*(k-1),128);
        memcpy(dmem+0xc20+p*128,answers[p]+128*(n-1),128);
        memcpy(dmem+0xe20+p*104,sums[p],k*4);
    }
    memcpy(dmem+0x220,carrier+1024*(last-n),1024);
    memcpy(dmem+0x620,carrier+1024*last,1024);
    memcpy(dmem+0xfd0,carrier+codes(g)+8*last,8);
    put32(dmem+0xff0,0x620);put32(dmem+0xff4,0xe20+4*(k-1));
    o->dmem_bad=inspect_sp(0,dmem,sizeof dmem);
    o->imem_bad=inspect_sp(4096,image->start,o->bytes);
    o->ok=!(o->out_bad|o->carrier_bad|o->guard_bad|o->act_bad|o->dmem_bad|o->imem_bad)
         && (o->sp_before&(SP_STATUS_HALTED|DMA_MASK))==SP_STATUS_HALTED
         && (o->sp_after&(DMA_MASK|FINISHED))==FINISHED
         && !((o->pi0|o->pi1)&7u);
}

static void measure(unsigned shape,unsigned index)
{
    const geometry *g=&panel[shape];
    const program *image=&images[shape][sequence[index]=='b'];
    observation *o=samples+shape*PER_SHAPE+index;
    o->bytes=(unsigned)(image->end-image->start);
    if(!o->bytes || o->bytes>4096 || o->bytes%8)failure("code_size");
    prepare(g);
    data_cache_hit_writeback((void *)image->start,o->bytes);
    o->setup0=count_read();
    upload(4096,image->start,o->bytes);
    upload(HEADER,dmem+HEADER,4096-HEADER);
    o->setup1=count_read();
    o->pi0=*PI_STATUS;
    if(o->pi0&7u)failure("pi_before");
    execute_command(o);
    o->pi1=*PI_STATUS;
    if(o->pi1&7u)failure("pi_after");
    inspect(g,image,o);
}

static void report(unsigned shape)
{
    const geometry *g=panel+shape;
    debugf("HAF,PLAN,shape=%c,arms=%s,rows=4,outputs=%u,k=%u,dram=%u,act=%u,sums=%u,out=%u,pitch=26880,bytes=%u,sp_bytes=%u,requests=%u\n",
        g->tag,sequence,g->strips*32,g->groups*64,g->base,ACT0,sum0(g),g->out0,payload(g),sp_bytes(g),requests(g));
    for(unsigned j=0;j<PER_SHAPE;j++){
        unsigned id=shape*PER_SHAPE+j;
        observation *o=samples+id;
        debugf("HAF,CASE,id=%u,shape=%c,arm=%c,warmup=%u,imem=%u,setup=%u,submit=%u,wait=%u,total=%u\n",
            id,g->tag,sequence[j],j<2,o->bytes,o->setup1-o->setup0,o->issued-o->sp0,o->sp1-o->issued,o->sp1-o->sp0);
        debugf("HAF,STAMP,id=%u,setup0=%u,setup1=%u,sp0=%u,issued=%u,sp1=%u\n",
            id,o->setup0,o->setup1,o->sp0,o->issued,o->sp1);
        debugf("HAF,IO,id=%u,pi0=0x%08x,pi1=0x%08x,before=0x%08x,after=0x%08x\n",
            id,o->pi0,o->pi1,o->sp_before,o->sp_after);
        debugf("HAF,CHECK,id=%u,words=%u,out_bad=%u,carrier_bad=%u,guard_bad=%u,act_bad=%u,dmem_bad=%u,imem_bad=%u,ok=%u\n",
            id,g->strips*128,o->out_bad,o->carrier_bad,o->guard_bad,o->act_bad,o->dmem_bad,o->imem_bad,o->ok);
    }
}

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("haidass_acc_family","haf28r1");
    debug_init_isviewer();
    debug_init_usblog();
    t64_status_update(&(t64_status_data){.phase="Haidass family"});
    *SP_STATUS=SP_WSTATUS_SET_HALT|SP_WSTATUS_CLEAR_INTR|SP_WSTATUS_CLEAR_SSTEP;
    MEMORY_BARRIER();
    debugf("HAF,BOOT,build=haf28r1,memory=%u,schema=1,shapes=3,cases=30\n",(unsigned)get_memory_size());
    reserve();
    unsigned errors=0;
    for(unsigned i=0;i<SHAPES;i++){
        if(!fixture(panel+i))failure("oracle");
        for(unsigned j=0;j<PER_SHAPE;j++){
            measure(i,j);
            errors+=!samples[i*PER_SHAPE+j].ok;
        }
    }
    for(unsigned i=0;i<SHAPES;i++)report(i);
    t64_status_update(&(t64_status_data){.phase="Done",.verification=errors?"FAIL":"PASS"});
    debugf("HAF,END,shapes=3,cases=30,errors=%u,pi_idle=1\n",errors);
    hold();
}
/* sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.67 */
