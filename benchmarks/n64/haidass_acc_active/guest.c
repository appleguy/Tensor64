#include <libdragon.h>
#include <rsp.h>
#include "fixture.h"
#include "payload.h"
#include "sdk/crash_recovery.h"
#include "sdk/common/t64_status.h"
#include "sdk/sc64aux.h"
#include "count.inc"
#define REPORT debugf
#include "sdk/rsp_weight_format_bench/q8_pi_pipe_mode6.inc"

extern const uint8_t wa_start[],wa_end[],wb_start[],wb_end[];
typedef struct {const uint8_t *start,*end;} program;
static const program images[]={{wa_start,wa_end},{wb_start,wb_end}};
enum { HEADER=544, DMA_MASK=SP_STATUS_DMA_BUSY|SP_STATUS_DMA_FULL,
       FINISHED=SP_STATUS_HALTED|SP_STATUS_BROKE };
/* One warmup per combination, then counterbalanced positions and predecessors.
   Lowercase suppresses WR_LEN. Uppercase launches the adjacent transfer. */
static const char sequence[]="aAbBaABbAbaBbBAaBabA";
_Static_assert(sizeof sequence==CASES+1,"case order");
typedef struct {
    unsigned wall0,len0,len1,setup0,setup1,sp0,issued,pi_prev,pi1,sp_prev,sp1,wall1;
    unsigned bytes,first,at_sp,idle,sp_before,sp_after,window;
    unsigned out_bad,carrier_bad,pi_bad,guard_bad,act_bad,dmem_bad,imem_bad,ok;
    bool restored;
    pipe_profile restore;
} observation;
static observation samples[CASES];
static _Alignas(16) uint8_t dmem[4096];
static pipe_profile profile;
static bool owned,saved_pi_irq,masked;
#include "restore.inc"

static void hold(void) __attribute__((noreturn));
static void hold(void){for(;;){sc64aux_poll();wait_ms(10);}}
static void failure(const char *reason) __attribute__((noreturn));
static void failure(const char *reason)
{
    *SP_STATUS=SP_WSTATUS_SET_HALT|SP_WSTATUS_CLEAR_INTR;
    MEMORY_BARRIER();
    restore_profile();
    if(masked){masked=false;enable_interrupts();}
    debugf("HAP,FAIL,reason=%s\n",reason);
    hold();
}
#include "io.inc"
#include "reserve.inc"
#include "upload.inc"
#include "inspect.inc"
#include "wide.inc"

static bool concurrent(unsigned i){return sequence[i]=='A'||sequence[i]=='B';}
static bool candidate(unsigned i){return sequence[i]=='B'||sequence[i]=='b';}

/* Wall is first address programming through both completions. Profile,
   verification, formatting and USB live outside it. */
static __attribute__((noinline,noclone))
void bracket(observation *o,const uint8_t *image,bool active)
{
    unsigned wall0=count_read();
    *PI_DRAM_ADDR=NEXT;
    *PI_CART_ADDR=CART;
    MEMORY_BARRIER();
    unsigned len0=count_read();
    if(active)*PI_WR_LEN=BYTES-1;
    MEMORY_BARRIER();
    unsigned len1=count_read();
    unsigned first=*PI_STATUS;
    unsigned setup0=count_read();
    upload(4096,image,o->bytes);
    upload(HEADER,dmem+HEADER,4096-HEADER);
    unsigned setup1=count_read();
    unsigned before=*SP_STATUS;
    unsigned at_sp=*PI_STATUS;
    unsigned sp0=count_read();
    *SP_PC=0;
    *SP_STATUS=SP_WSTATUS_CLEAR_HALT|SP_WSTATUS_CLEAR_BROKE|SP_WSTATUS_CLEAR_INTR|
               SP_WSTATUS_CLEAR_INTR_BREAK|SP_WSTATUS_CLEAR_SSTEP;
    MEMORY_BARRIER();
    unsigned issued=count_read();
    unsigned pi_prev=active?issued:len1,pi1=len1,sp_prev=issued,sp1=issued;
    unsigned idle=first,after=before;
    bool pi_done=!active,sp_done=false;
    /* The two status reads share a sample tag. A tie resolves no bus order.
       Continue sampling both registers on every pass, including idle cases. */
    do{
        unsigned pi=*PI_STATUS;
        unsigned sp=*SP_STATUS;
        unsigned sample=count_read();
        if(sample-wall0>TICKS_FROM_MS(250))failure("timeout");
        if(pi&4u)failure("pi_error");
        if(!active && (pi&3u))failure("unexpected_pi");
        if(!pi_done){
            if(pi&3u)pi_prev=sample;
            else {pi_done=true;pi1=sample;idle=pi;}
        }
        if(!sp_done){
            if((sp&(FINISHED|DMA_MASK))!=FINISHED)sp_prev=sample;
            else {sp_done=true;sp1=sample;after=sp;}
        }
    }while(!sp_done||!pi_done);
    o->wall1=count_read();
    o->wall0=wall0;o->len0=len0;o->len1=len1;
    o->setup0=setup0;o->setup1=setup1;o->sp0=sp0;o->issued=issued;
    o->pi_prev=pi_prev;o->pi1=pi1;o->sp_prev=sp_prev;o->sp1=sp1;
    o->first=first;o->at_sp=at_sp;o->idle=idle;o->sp_before=before;o->sp_after=after;
}

static void measure(unsigned i)
{
    const program *img=images+candidate(i);
    observation *o=samples+i;
    bool active=concurrent(i);
    o->bytes=(unsigned)(img->end-img->start);
    if(o->bytes!=(candidate(i)?1856u:1616u))failure("image_length");
    prepare(panel);
    data_cache_hit_writeback((void *)img->start,o->bytes);
    if(owned || !profile_pi_idle() || t64_pi_read()!=profile_boot)failure("pi_idle");
    profile=(pipe_profile){0};
    unsigned start=count_read();
    saved_pi_irq=(*(volatile uint32_t *)0xa430000cu&0x10u)!=0;
    set_PI_interrupt(0);
    owned=true;
    if(!pipe_profile_enter(&profile))failure("profile_enter");
    disable_interrupts();
    masked=true;
    *PI_STATUS=2;
    MEMORY_BARRIER();
    bracket(o,img->start,active);
    *PI_STATUS=2;
    MEMORY_BARRIER();
    o->restored=restore_profile();
    masked=false;
    enable_interrupts();
    o->window=count_read()-start;
    o->restore=profile;
    if(!o->restored || (o->idle&7u))failure("restore");
    if((o->first|o->at_sp)&4u)failure("pi_status");
    if(active){
        if(!(o->first&1u)||!(o->at_sp&1u))failure("missed_overlap");
    }else if((o->first|o->at_sp)&3u)failure("idle_busy");
    const volatile uint8_t *next=unc(NEXT);
    for(unsigned j=0;j<BYTES;j++)
        o->pi_bad+=next[j]!=(active?sample_byte(j):0xa5);
    inspect(panel,img,o);
}

static void report(unsigned i)
{
    observation *o=samples+i;
    pipe_profile *p=&o->restore;
    unsigned active=concurrent(i),pi=active?o->pi1-o->wall0:0;
    unsigned tail=pi>o->sp1-o->wall0 ? o->pi1-o->sp1:0;
    debugf("HAP,PROFILE,id=%u,mode=%s,boot=0x%08x,data=0x%08x,restored=0x%08x,fast_on=0x%08x,fast_end=0x%08x,fast_off=0x%08x,window=%u,ok=%u\n",
           i,pipe_profile_mode(),(unsigned)profile_boot,(unsigned)p->data,(unsigned)p->restored,
           (unsigned)p->fast_on,(unsigned)p->fast_end,(unsigned)p->fast_off,o->window,o->restored);
    debugf("HAP,CASE,id=%u,arm=%c,active=%u,warmup=%u,imem=%u,setup=%u,pi=%u,submit=%u,wait=%u,total=%u,tail=%u,wall=%u\n",
           i,candidate(i)?'b':'a',active,i<4,o->bytes,o->setup1-o->setup0,pi,
           o->issued-o->sp0,o->sp1-o->issued,o->sp1-o->sp0,tail,o->wall1-o->wall0);
    debugf("HAP,STAMP,id=%u,wall0=%u,len0=%u,len1=%u,setup0=%u,setup1=%u,sp0=%u,issued=%u,pi_prev=%u,pi1=%u,sp_prev=%u,sp1=%u,wall1=%u\n",
           i,o->wall0,o->len0,o->len1,o->setup0,o->setup1,o->sp0,o->issued,o->pi_prev,o->pi1,o->sp_prev,o->sp1,o->wall1);
    debugf("HAP,IO,id=%u,wr_len=%u,first=0x%08x,at_sp=0x%08x,idle=0x%08x,before=0x%08x,after=0x%08x\n",
           i,active?BYTES-1:0,o->first,o->at_sp,o->idle,o->sp_before,o->sp_after);
    debugf("HAP,CHECK,id=%u,words=896,out_bad=%u,carrier_bad=%u,pi_bad=%u,guard_bad=%u,act_bad=%u,dmem_bad=%u,imem_bad=%u,ok=%u\n",
           i,o->out_bad,o->carrier_bad,o->pi_bad,o->guard_bad,o->act_bad,o->dmem_bad,o->imem_bad,o->ok);
}

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("haidass_acc_active","hap28r1");
    debug_init_isviewer();
    debug_init_usblog();
    t64_status_update(&(t64_status_data){.phase="ACC active PI"});
    *SP_STATUS=SP_WSTATUS_SET_HALT|SP_WSTATUS_CLEAR_INTR|SP_WSTATUS_CLEAR_SSTEP;
    MEMORY_BARRIER();
    if(!pipe_profile_init())failure("profile_init");
    debugf("HAP,BOOT,build=hap28r1,memory=%u,schema=1,cases=20\n",(unsigned)get_memory_size());
    reserve();
    if(!fixture(panel)||panel->base!=CURRENT||payload(panel)!=BYTES)failure("geometry");
    debugf("HAP,PLAN,arms=%s,rows=4,outputs=224,k=512,cart=0x%08x,dram=%u,next=%u,act=%u,sums=%u,out=%u,pitch=26880,bytes=%u,sp_bytes=%u,requests=%u\n",
           sequence,CART,CURRENT,NEXT,ACT0,sum0(panel),panel->out0,BYTES,sp_bytes(panel),requests(panel));
    unsigned errors=0,restored=1;
    for(unsigned i=0;i<CASES;i++){
        measure(i);
        errors+=!samples[i].ok;
        restored&=samples[i].restored;
    }
    for(unsigned i=0;i<CASES;i++)report(i);
    t64_status_update(&(t64_status_data){.phase="Done",.verification=errors?"FAIL":"PASS"});
    debugf("HAP,END,mode=%s,cases=20,errors=%u,restored=%u\n",pipe_profile_mode(),errors,restored);
    hold();
}
/* sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.75 */
