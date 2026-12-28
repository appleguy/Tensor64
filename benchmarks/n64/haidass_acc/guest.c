#include <libdragon.h>
#include <rsp.h>
#include "fixture.h"
#include "sdk/crash_recovery.h"
#include "sdk/common/t64_status.h"
#include "sdk/sc64aux.h"

/* Use the console runner's Count hazard spacing at every observable endpoint. */
static inline unsigned count_read(void)
{
    unsigned t;
    __asm__ volatile (".set push\n.set noreorder\nmfc0 %0,$9\n"
                      "nop\nnop\nnop\nnop\n.set pop" : "=r"(t) :: "memory");
    return t;
}
#define REPORT debugf
#include "sdk/rsp_weight_format_bench/q8_pi_pipe_mode6.inc"

extern const uint8_t control_start[], control_end[], peeled_start[], peeled_end[];
enum { HEADER=544, DMA_MASK=SP_STATUS_DMA_BUSY|SP_STATUS_DMA_FULL,
       FINISHED=SP_STATUS_HALTED|SP_STATUS_BROKE };
static const char arms[]="ababbabaab"; /* two warmups then ABBA BAAB */
static _Alignas(16) uint8_t dmem[4096];
static bool owned, saved_pi_irq;
static pipe_profile profile;

typedef struct {
    unsigned pi0,len0,len1,pi1,setup0,setup1,sp0,issued,sp1;
    unsigned bytes,pi_first,pi_idle,sp_before,sp_after,window;
    unsigned bad,carrier_bad,guard_bad,act_bad,dmem_bad,imem_bad;
    pipe_profile restore;
    bool restored,ok;
} observation;
static observation results[CASES];

static void hold(void) __attribute__((noreturn));
static void hold(void)
{
    for(;;){sc64aux_poll();wait_ms(10);}
}

static bool restore_profile(void)
{
    if(!owned)return true;
    if(!profile_pi_idle())profile_reset_pi();
    bool ok=pipe_profile_leave(&profile);
    if(!ok)pipe_profile_recover();
    if(!profile_pi_idle() || profile_arming || t64_pi_read()!=profile_boot){
        profile_reset_pi();
        pipe_profile_recover();
        if(!profile_pi_idle() || profile_arming || t64_pi_read()!=profile_boot)
            for(;;){}
    }
    set_PI_interrupt(saved_pi_irq);
    owned=false;
    return ok && profile.restored==profile_boot &&
           (!profile_supported || (profile.data==PIPE_C_TUNED &&
            profile.fast_on>>16==0x5b06 && profile.fast_end>>16==0x5b06 &&
            profile.fast_off>>16==0x5b00));
}

static void failure(const char *why) __attribute__((noreturn));
static void failure(const char *why)
{
    *SP_STATUS=SP_WSTATUS_SET_HALT|SP_WSTATUS_CLEAR_INTR;
    MEMORY_BARRIER();
    restore_profile();
    debugf("HAC,FAIL,reason=%s\n",why);
    hold();
}

static inline volatile uint8_t *unc(unsigned addr)
{
    return (volatile uint8_t *)(uintptr_t)(0xa0000000u|addr);
}

/* Own the actual arena before touching the uncached aliases. */
static void reserve(void)
{
    unsigned vi=*(volatile uint32_t *)0xa4400004u;
    if(get_memory_size()!=8388608 || !vi || vi>DRAM-320u*512u*4u-GUARD)
        failure("memory");
    const unsigned size=0x6f1800;
    void *base=malloc_uncached_aligned(GUARD,size);
    if(!base || PhysicalAddr(base)>DRAM-GUARD || PhysicalAddr(base)+size< SUM0+3*PITCH+32+GUARD ||
       PhysicalAddr(base)+size>7597480){
        debugf("HAC,LEASE,base=0x%08x,size=%u,vi=0x%08x\n",base?(unsigned)PhysicalAddr(base):0u,size,vi);
        failure("lease");
    }
}

static unsigned diff(unsigned addr,const uint8_t *ref,unsigned n)
{
    unsigned bad=0;
    volatile uint8_t *p=unc(addr);
    for(unsigned i=0;i<n;i++)bad+=p[i]!=(ref?ref[i]:0xa5);
    return bad;
}
static void seed(unsigned addr,const uint8_t *src,unsigned n)
{
    volatile uint8_t *p=unc(addr);
    for(unsigned i=0;i<n;i++)p[i]=src?src[i]:0xa5;
}

static void prepare(void)
{
    seed(DRAM-GUARD,NULL,BYTES+2*GUARD);
    for(unsigned p=0;p<ROWS;p++){
        unsigned d=p*PITCH;
        seed(OUT0+d-GUARD,NULL,256+2*GUARD);
        seed(ACT0+d-GUARD,NULL,GUARD);
        seed(ACT0+d,activation[p],1024);
        seed(SUM0+d,sums[p],32);
        seed(SUM0+d+32,NULL,GUARD);
    }
    MEMORY_BARRIER();
    /* Preserve the complete RSPQ prefix, even though this is a bare-SP probe. */
    for(unsigned i=0;i<HEADER;i+=4)put32(dmem+i,*(volatile uint32_t *)(0xa4000000u+i));
    memset(dmem+HEADER,0xa5,4096-HEADER);
    const unsigned c[]={15,4096,256,16,0,0,0,0};
    for(unsigned i=0;i<8;i++)put16(dmem+0xfc0+2*i,c[i]);
    put32(dmem+0xfd8,DRAM);put32(dmem+0xfdc,ACT0);
    put32(dmem+0xfe0,SUM0);put32(dmem+0xfe4,OUT0);
    data_cache_hit_writeback(dmem,sizeof dmem);
}

static inline void wait_dma(void)
{
    unsigned start=count_read();
    while(*SP_STATUS&DMA_MASK)
        if(count_read()-start>TICKS_FROM_MS(250))failure("sp_dma");
}
static void upload(unsigned dst,const uint8_t *src,unsigned size)
{
    wait_dma();
    *SP_DMA_SPADDR=dst;
    *SP_DMA_RAMADDR=PhysicalAddr(src);
    *SP_DMA_RDLEN=size-1;
    wait_dma();
}

static __attribute__((noinline,noclone)) void transfer(observation *o)
{
    if(owned || !profile_pi_idle() || t64_pi_read()!=profile_boot)failure("pi_idle");
    profile=(pipe_profile){0};
    unsigned start=count_read();
    saved_pi_irq=(*(volatile uint32_t *)0xa430000cu&0x10u)!=0;
    set_PI_interrupt(0);
    owned=true;
    if(!pipe_profile_enter(&profile))failure("profile_enter");
    *PI_STATUS=2;
    MEMORY_BARRIER();
    o->pi0=count_read();
    *PI_DRAM_ADDR=DRAM;
    *PI_CART_ADDR=CART;
    MEMORY_BARRIER();
    o->len0=count_read();
    *PI_WR_LEN=BYTES-1;
    MEMORY_BARRIER();
    o->len1=count_read();
    unsigned st=*PI_STATUS;
    o->pi_first=st;
    while(st&3u){
        if(count_read()-o->pi0>TICKS_FROM_MS(250))failure("pi_timeout");
        st=*PI_STATUS;
    }
    o->pi_idle=st;
    o->pi1=count_read();
    *PI_STATUS=2;
    MEMORY_BARRIER();
    o->restored=restore_profile();
    o->window=count_read()-start;
    o->restore=profile;
    if(!o->restored || (st&7u))failure("pi_restore");
}

static __attribute__((noinline,noclone)) void execute_command(observation *o)
{
    disable_interrupts();
    unsigned before=*SP_STATUS;
    unsigned start=count_read();
    *SP_PC=0;
    *SP_STATUS=SP_WSTATUS_CLEAR_HALT|SP_WSTATUS_CLEAR_BROKE|SP_WSTATUS_CLEAR_INTR|
               SP_WSTATUS_CLEAR_INTR_BREAK|SP_WSTATUS_CLEAR_SSTEP;
    MEMORY_BARRIER();
    unsigned issued=count_read();
    unsigned end_status;
    do{
        end_status=*SP_STATUS;
        if(count_read()-start>TICKS_FROM_MS(250)){
            enable_interrupts();
            failure("sp_timeout");
        }
    }while((end_status&(DMA_MASK|FINISHED))!=FINISHED);
    unsigned end=count_read();
    enable_interrupts();
    o->sp0=start;o->issued=issued;o->sp1=end;
    o->sp_before=before;o->sp_after=end_status;
}

static unsigned inspect_sp(unsigned addr,const uint8_t *src,unsigned size)
{
    unsigned bad=0;
    for(unsigned i=0;i<size;i+=4){
        unsigned sample=*(volatile uint32_t *)(0xa4000000u+addr+i);
        for(unsigned j=0;j<4;j++)bad+=((sample>>(24-8*j))&255u)!=src[i+j];
    }
    return bad;
}

static void inspect(observation *o,const uint8_t *code)
{
    o->carrier_bad=diff(DRAM,carrier,BYTES);
    o->guard_bad=diff(DRAM-GUARD,NULL,GUARD)+diff(DRAM+BYTES,NULL,GUARD);
    for(unsigned p=0;p<ROWS;p++){
        unsigned d=p*PITCH;
        o->bad+=diff(OUT0+d,answers[p],256);
        o->act_bad+=diff(ACT0+d,activation[p],1024)+diff(SUM0+d,sums[p],32);
        o->guard_bad+=diff(OUT0+d-GUARD,NULL,GUARD)+diff(OUT0+d+256,NULL,GUARD)
            +diff(ACT0+d-GUARD,NULL,GUARD)+diff(SUM0+d+32,NULL,GUARD);
        memcpy(dmem+0xa20+128*p,activation[p]+7*128,128);
        memcpy(dmem+0xc20+128*p,answers[p]+128,128);
        memcpy(dmem+0xe20+104*p,sums[p],32);
    }
    memcpy(dmem+0x220,carrier+13*1024,1024);
    memcpy(dmem+0x620,carrier+15*1024,1024);
    memcpy(dmem+0xfd0,carrier+CODE_BYTES+15*8,8);
    put32(dmem+0xff0,0x620);put32(dmem+0xff4,0xe20+28);
    o->dmem_bad=inspect_sp(0,dmem,sizeof dmem);
    o->imem_bad=inspect_sp(4096,code,o->bytes);
    o->ok=o->restored && !(o->bad|o->guard_bad|o->carrier_bad|o->act_bad|o->dmem_bad|o->imem_bad)
         && (o->sp_before&(SP_STATUS_HALTED|DMA_MASK))==SP_STATUS_HALTED
         && (o->sp_after&(DMA_MASK|FINISHED))==FINISHED;
}

static void report(unsigned i)
{
    observation *o=results+i;
    pipe_profile *p=&o->restore;
    debugf("HAC,PROFILE,id=%u,mode=%s,boot=0x%08x,data=0x%08x,restored=0x%08x,fast_on=0x%08x,fast_end=0x%08x,fast_off=0x%08x,window=%u,ok=%u\n",
        i,pipe_profile_mode(),(unsigned)profile_boot,(unsigned)p->data,(unsigned)p->restored,
        (unsigned)p->fast_on,(unsigned)p->fast_end,(unsigned)p->fast_off,o->window,o->restored);
    debugf("HAC,CASE,id=%u,arm=%c,warmup=%u,imem=%u,setup=%u,pi=%u,submit=%u,wait=%u,total=%u\n",
        i,arms[i],i<2,o->bytes,o->setup1-o->setup0,o->pi1-o->pi0,o->issued-o->sp0,o->sp1-o->issued,o->sp1-o->sp0);
    debugf("HAC,STAMP,id=%u,setup0=%u,setup1=%u,pi0=%u,len0=%u,len1=%u,pi1=%u,sp0=%u,issued=%u,sp1=%u\n",
        i,o->setup0,o->setup1,o->pi0,o->len0,o->len1,o->pi1,o->sp0,o->issued,o->sp1);
    debugf("HAC,IO,id=%u,wr_len=%u,first=0x%08x,idle=0x%08x,before=0x%08x,after=0x%08x\n",
        i,BYTES-1,o->pi_first,o->pi_idle,o->sp_before,o->sp_after);
    debugf("HAC,CHECK,id=%u,words=256,out_bad=%u,pi_bad=%u,guard_bad=%u,act_bad=%u,dmem_bad=%u,imem_bad=%u,ok=%u\n",
        i,o->bad,o->carrier_bad,o->guard_bad,o->act_bad,o->dmem_bad,o->imem_bad,o->ok);
}

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("haidass_acc","hac28r1");
    debug_init_isviewer();
    debug_init_usblog();
    t64_status_update(&(t64_status_data){.phase="Haidass ACC"});
    *SP_STATUS=SP_WSTATUS_SET_HALT|SP_WSTATUS_CLEAR_INTR|SP_WSTATUS_CLEAR_SSTEP;
    MEMORY_BARRIER();
    if(!pipe_profile_init())failure("profile_init");
    debugf("HAC,BOOT,build=hac28r1,memory=%u,schema=1,cases=10\n",(unsigned)get_memory_size());
    reserve();
    make_fixture();
    debugf("HAC,PLAN,arms=%s,rows=4,outputs=64,k=512,cart=0x%08x,dram=0x%08x,bytes=16512,sp_bytes=25856,requests=122\n",
           arms,CART,DRAM);
    unsigned errors=0,restored=1;
    for(unsigned i=0;i<CASES;i++){
        bool b=arms[i]=='b';
        const uint8_t *code=b?peeled_start:control_start;
        observation *o=results+i;
        o->bytes=(unsigned)((b?peeled_end:control_end)-code);
        if(!o->bytes || o->bytes>4096 || o->bytes%8)failure("code_size");
        prepare();
        data_cache_hit_writeback((void *)code,o->bytes);
        o->setup0=count_read();
        upload(4096,code,o->bytes);
        upload(HEADER,dmem+HEADER,4096-HEADER);
        o->setup1=count_read();
        transfer(o);
        execute_command(o);
        inspect(o,code);
        errors+=!o->ok;
        restored&=o->restored;
    }
    for(unsigned i=0;i<CASES;i++)report(i);
    t64_status_update(&(t64_status_data){.phase="Done",.verification=errors?"FAIL":"PASS"});
    debugf("HAC,END,mode=%s,cases=10,errors=%u,restored=%u\n",pipe_profile_mode(),errors,restored);
    hold();
}
/* sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.58 */
