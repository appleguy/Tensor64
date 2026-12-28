/* Same guest framing and the same B image for both row placements. */
#include "hpr_runtime.inc"

static unsigned base_act(const geometry *g){return g->out0+13312;}
static unsigned base_sum(const geometry *g){return base_act(g)+1024;}
#include "hpr_prepare.inc"

/* Preserve the HAP stamp order and joint observation point. Collect
   occupancy samples using those same two status words, without introducing
   any additional MMIO reads. DMA busy does not imply an RSP stall. */
static __attribute__((noinline,noclone))
void bracket(observation *o,const uint8_t *image,bool active)
{
    unsigned wall0=count_read();
    *PI_DRAM_ADDR=NEXT;
    *PI_CART_ADDR=CART;
    MEMORY_BARRIER();
    unsigned len0=count_read();
    if(active)*PI_WR_LEN=PI_BYTES-1;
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
    unsigned n=0,pb=0,sl=0,db=0,df=0,ps=0,pd=0;
    do{
        unsigned pi=*PI_STATUS;
        unsigned sp=*SP_STATUS;
        unsigned sample=count_read();
        if(sample-wall0>TICKS_FROM_MS(250))failure("timeout");
        if(pi&4u)failure("pi_error");
        unsigned b=(pi&3u)!=0;
        unsigned live=(sp&(FINISHED|DMA_MASK))!=FINISHED;
        unsigned dma=(sp&SP_STATUS_DMA_BUSY)!=0;
        if(!active && b)failure("unexpected_pi");
        ++n;
        pb+=b;sl+=live;db+=dma;df+=(sp&SP_STATUS_DMA_FULL)!=0;
        ps+=b&live;pd+=b&dma;
        if(!pi_done){
            if(b)pi_prev=sample;
            else {pi_done=true;pi1=sample;idle=pi;}
        }
        if(!sp_done){
            if(live)sp_prev=sample;
            else {sp_done=true;sp1=sample;after=sp;}
        }
    }while(!sp_done||!pi_done);
    o->wall1=count_read();
    o->wall0=wall0;o->len0=len0;o->len1=len1;
    o->setup0=setup0;o->setup1=setup1;o->sp0=sp0;o->issued=issued;
    o->pi_prev=pi_prev;o->pi1=pi1;o->sp_prev=sp_prev;o->sp1=sp1;
    o->first=first;o->at_sp=at_sp;o->idle=idle;o->sp_before=before;o->sp_after=after;
    o->samples=n;o->pi_busy=pb;o->sp_live=sl;o->dma_busy=db;o->dma_full=df;
    o->pi_sp=ps;o->pi_dma=pd;
}

static void measure(unsigned i)
{
    const program *img=images;
    observation *o=samples+i;
    bool active=concurrent(i),alternate=candidate(i);
    geometry g=panel[0];
    if(alternate)g.out0=ALT_OUT;
    unsigned unused=alternate?ROW_A:ROW_B;
    o->bytes=(unsigned)(img->end-img->start);
    if(o->bytes!=1856u)failure("image_length");
    /* Seed the selected inputs and sentinel the unused row block. That
       block, the interposed weight slot and both outer guards must survive. */
    seed(unused,NULL,4*PITCH);
    prepare(&g);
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
    for(unsigned j=0;j<PI_BYTES;j++)
        o->pi_bad+=next[j]!=(active?sample_byte(j):0xa5);
    inspect(&g,img,o);
    o->guard_bad+=diff(unused,NULL,4*PITCH);
    o->ok=o->ok&&!o->guard_bad;
}

#include "hpr_report.inc"

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("haidass_prefix_row","hpr28r1");
    debug_init_isviewer();
    debug_init_usblog();
    t64_status_update(&(t64_status_data){.phase="KV row placement"});
    *SP_STATUS=SP_WSTATUS_SET_HALT|SP_WSTATUS_CLEAR_INTR|SP_WSTATUS_CLEAR_SSTEP;
    MEMORY_BARRIER();
    if(!pipe_profile_init())failure("profile_init");
    debugf("HPR,BOOT,build=hpr28r1,memory=%u,schema=1,cases=20\n",(unsigned)get_memory_size());
    reserve();
    if(!fixture(panel)||panel->base!=CURRENT||payload(panel)!=BYTES||
       base_act(panel)!=ACT0||base_sum(panel)!=sum0(panel))failure("geometry");
    debugf("HPR,PLAN,arms=%s,rows=4,outputs=224,k=512,cart=0x%08x,dram=%u,next=%u,"
           "act=%u,sums=%u,out=%u,alt_act=%u,alt_sums=%u,alt_out=%u,pitch=26880,"
           "bytes=%u,pi_bytes=%u,sp_bytes=%u,requests=%u\n",
           sequence,CART,CURRENT,NEXT,ACT0,sum0(panel),panel->out0,ALT_ACT,ALT_SUM,ALT_OUT,
           BYTES,PI_BYTES,sp_bytes(panel),requests(panel));
    unsigned errors=0,restored=1;
    for(unsigned i=0;i<CASES;i++){
        measure(i);
        errors+=!samples[i].ok;
        restored&=samples[i].restored;
    }
    for(unsigned i=0;i<CASES;i++)report(i);
    t64_status_update(&(t64_status_data){.phase="Done",.verification=errors?"FAIL":"PASS"});
    debugf("HPR,END,mode=%s,cases=20,errors=%u,restored=%u\n",pipe_profile_mode(),errors,restored);
    hold();
}
/* sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.89 */
