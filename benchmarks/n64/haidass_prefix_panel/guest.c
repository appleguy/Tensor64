#include "hpn_runtime.inc"
#include "panel.h"

/* a and b use eight startup reads. c and d use one. b and d read
   activation groups in one 512-byte transfer. Codes and sums stay put. */
static unsigned path_id(unsigned i){return ((unsigned)sequence[i]|32u)-'a';}
static bool concurrent(unsigned i){return (unsigned)sequence[i]<'a';}

/* This is a deliberately visible fallback for an existing row producer.
   Both source and destination are uncached, 16-byte aligned. */
static __attribute__((noinline,noclone))
void pack_rows(void)
{
    for(unsigned k=0;k<8;k++)for(unsigned row=0;row<4;row++){
        const volatile uint64_t *from=(const volatile uint64_t *)unc(ALT_ACT+PITCH*row+128*k);
        volatile uint64_t *to=(volatile uint64_t *)unc(PANEL+panel_offset(row,k));
        for(unsigned i=0;i<16;i++)to[i]=from[i];
    }
    MEMORY_BARRIER();
}

static unsigned check_panel(bool packed)
{
    unsigned bad=diff(PANEL-GUARD,NULL,GUARD)+diff(PANEL+PANEL_BYTES,NULL,GUARD);
    for(unsigned k=0;k<8;k++)for(unsigned row=0;row<4;row++){
        const uint8_t *ref=packed?activation[row]+128*k:NULL;
        bad+=diff(PANEL+512*k+128*row,ref,128);
    }
    return bad;
}

#include "hpn_bracket.inc"

static void measure(unsigned i)
{
    unsigned path=path_id(i);
    const program *img=images+path;
    bool packed=(path&1u)!=0,active=concurrent(i);
    observation *o=samples+i;
    geometry g=panel[0];
    g.out0=ALT_OUT;
    o->bytes=(unsigned)(img->end-img->start);
    if(!o->bytes || o->bytes>4096 || (o->bytes&7u))failure("image_length");
    seed(ROW_A,NULL,4*PITCH);
    seed(PANEL-GUARD,NULL,PANEL_BYTES+2*GUARD);
    prepare(&g);
    if(packed){
        put32(dmem+0xfdc,PANEL);
        data_cache_hit_writeback(dmem,sizeof dmem);
    }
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
    unsigned pack0=count_read(),pack1=pack0;
    if(packed){pack_rows();pack1=count_read();}
    MEMORY_BARRIER();
    bracket(o,img->start,active);
    o->pack0=pack0;o->pack1=pack1;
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
    o->guard_bad+=diff(ROW_A,NULL,4*PITCH);
    o->panel_bad=check_panel(packed);
    o->ok=o->ok&&!o->guard_bad&&!o->panel_bad;
}

static void report_panel(unsigned i,observation *o)
{
    unsigned path=path_id(i);
    debugf("HPN,PACK,id=%u,packed=%u,wide=%u,bytes=%u,pack0=%u,pack1=%u,reformat=%u,charged=%u,bad=%u\n",
           i,path&1u,path>>1,(path&1u)?PANEL_BYTES:0u,o->pack0,o->pack1,
           o->pack1-o->pack0,o->wall1-o->pack0,o->panel_bad);
}
#include "hpn_report.inc"

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("haidass_prefix_panel","hpn28r1");
    debug_init_isviewer();
    debug_init_usblog();
    t64_status_update(&(t64_status_data){.phase="Four-row DMA panels"});
    *SP_STATUS=SP_WSTATUS_SET_HALT|SP_WSTATUS_CLEAR_INTR|SP_WSTATUS_CLEAR_SSTEP;
    MEMORY_BARRIER();
    if(!pipe_profile_init())failure("profile_init");
    debugf("HPN,BOOT,build=hpn28r1,memory=%u,schema=1,cases=40\n",(unsigned)get_memory_size());
    reserve();
    if(!fixture(panel)||panel->base!=CURRENT||payload(panel)!=BYTES||requests(panel)!=417)failure("geometry");
    debugf("HPN,PLAN,arms=%s,rows=4,outputs=224,k=512,cart=0x%08x,dram=%u,next=%u,"
           "act=%u,sums=%u,out=%u,pitch=26880,panel=%u,bytes=%u,pi_bytes=%u,sp_bytes=%u\n",
           sequence,CART,CURRENT,NEXT,ALT_ACT,ALT_SUM,ALT_OUT,PANEL,BYTES,PI_BYTES,sp_bytes(panel));
    unsigned errors=0,restored=1;
    for(unsigned i=0;i<CASES;i++){
        measure(i);
        errors+=!samples[i].ok;
        restored&=samples[i].restored;
    }
    for(unsigned i=0;i<CASES;i++)report(i);
    t64_status_update(&(t64_status_data){.phase="Done",.verification=errors?"FAIL":"PASS"});
    debugf("HPN,END,mode=%s,cases=40,errors=%u,restored=%u\n",pipe_profile_mode(),errors,restored);
    hold();
}
/* sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.92 */
