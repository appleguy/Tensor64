/* The original signed scalar oracle and kernel images are emitted above.
 * PhysicalAddr operands use the same borrowed g2/g3 leases as HRA. */
typedef struct {
    unsigned setup0,setup1,sp0,issued,sp_prev,sp1,end,before,after;
} launch;
typedef struct {
    launch cmd[2];
    unsigned wall0,len0,len1,pi_prev,pi1,wall1,first,at_sp,idle;
} observation;
typedef struct {
    unsigned wall0,len0,len1,pi_prev,pi1,first,idle;
} serial_stamp;
typedef struct {
    serial_stamp reads[SERIAL];
    observation ops[SLABS];
    launch pack;
    unsigned pack0,pack1,window,restored,ok;
    unsigned out_bad,carrier_bad,panel_bad,guard_bad,act_bad,dmem_bad,imem_bad;
    pipe_profile saved;
} trial;

enum { GOLD=0x540000, EXPECTED=0x560000 };
_Static_assert(GOLD>PANEL1+GROUP_BYTES+GUARD && GOLD+ROWS*4*OUTPUTS<EXPECTED,"gold");
_Static_assert(EXPECTED+LIMIT-RING<RING-GUARD,"verification lease");
static trial record[CASES];
static _Alignas(16) uint8_t desc[SLABS+1][2][4096];
static uint8_t dmem[4096];
static const unsigned lengths[]={1816,840,2320,1856};

#include "brackets.inc"

/* Independent verification-only output and final ring images. Never read
 * either in a measurement interval. The final fixture is also the M oracle. */
static void reference(void)
{
    if(!valid_sweep() || payload(panel)!=BYTES || requests(panel)!=417 ||
       sp_bytes(panel)!=90176 || payload(panel+1)!=49536)failure("layout");
    make_reference();
    for(unsigned i=0;i<4;i++){
        if((unsigned)(images[i].end-images[i].start)!=lengths[i])failure("image");
        data_cache_hit_writeback((void *)images[i].start,lengths[i]);
    }
    for(unsigned i=0;i<HEADER;i+=4)put32(dmem+i,*(volatile uint32_t *)(0xa4000000u+i));
    for(unsigned n=0;n<SLABS;n++){
        first_row=n*224;
        geometry g=slab(n);
        if(!fixture(&g))failure("fixture");
        seed(EXPECTED+(g.base-RING),carrier,payload(&g));
        for(unsigned p=0;p<ROWS;p++)seed(GOLD+p*4*OUTPUTS+n*PER_ROW,answers[p],128*g.strips);
    }
    for(unsigned j=gate_piece[SLABS];j<CUTS;j++){
        volatile uint8_t *dest=unc(EXPECTED+pieces[j].dest-RING);
        for(unsigned k=0;k<pieces[j].bytes;k++)dest[k]=down_byte(j,k);
    }
    MEMORY_BARRIER();
}

static void describe(unsigned n,unsigned j,bool paired)
{
    bool prep=n==SLABS,tail=n==14;
    geometry g=slab(prep?0:n);
    uint8_t *h=desc[n][j];
    const unsigned constants[]={15,4096,256,16,paired?1u:0u,0,0,0};
    memset(h+HEADER,0xa5,4096-HEADER);
    for(unsigned i=0;i<8;i++)put16(h+0xfc0+2*i,constants[i]);
    put32(h+0xfd8,g.base);
    put32(h+0xfdc,paired?BOTH:tail?row_at(j*4)+ACT:panel_at(j));
    if(paired){
        for(unsigned p=0;p<ROWS;p++){
            put32(h+0xf20+4*p,row_at(p)+ACT);
            put32(h+0xf40+4*p,row_at(p)+g.out0);
        }
    }else{
        put32(h+0xfe0,row_at(j*4)+SUMS);
        put32(h+0xfe4,row_at(j*4)+g.out0);
    }
}

/* Poison every live output and the ring. M consumes the original activations
 * and sums, so neither packed scratch layout survives as a tail dependency. */
static void reset_trial(bool pair)
{
    volatile uint64_t *ring=(volatile uint64_t *)unc(RING-GUARD);
    for(unsigned i=0;i<(LIMIT-RING+2*GUARD)/8;i++)ring[i]=UINT64_C(0xa5a5a5a5a5a5a5a5);
    seed(BOTH-GUARD,NULL,PANEL1+GROUP_BYTES-BOTH+2*GUARD);
    for(unsigned p=0;p<ROWS;p++){
        unsigned r=row_at(p);
        seed(r+OUT-GUARD,NULL,4*OUTPUTS+GUARD);
        seed(r+ACT,activation[p],1024);
        seed(r+SUMS,sums[p],32);
        seed(r+SUMS+32,NULL,GUARD);
    }
    for(unsigned n=0;n<SLABS;n++){
        bool both=pair&&n<14;
        describe(n,0,both);
        if(!both)describe(n,1,false);
    }
    if(pair)describe(SLABS,0,true);
    data_cache_hit_writeback(desc,sizeof desc);
    MEMORY_BARRIER();
}

static __attribute__((noinline,noclone))
void pack_eight(launch *c)
{
    unsigned start=count_read();
    upload(4096,images[1].start,lengths[1]);
    upload(HEADER,desc[SLABS][0]+HEADER,4096-HEADER);
    unsigned ready=count_read();
    unsigned before=*SP_STATUS;
    unsigned sp0=count_read();
    *SP_PC=0;
    *SP_STATUS=SP_WSTATUS_CLEAR_HALT|SP_WSTATUS_CLEAR_BROKE|SP_WSTATUS_CLEAR_INTR|
               SP_WSTATUS_CLEAR_INTR_BREAK|SP_WSTATUS_CLEAR_SSTEP;
    MEMORY_BARRIER();
    unsigned issued=count_read(),prev=issued,after,sp1;
    for(;;){
        after=*SP_STATUS;
        sp1=count_read();
        if(sp1-start>TICKS_FROM_MS(250))failure("prep_timeout");
        if((after&(FINISHED|DMA_MASK))==FINISHED)break;
        prev=sp1;
    }
    unsigned pi=*PI_STATUS;
    unsigned end=count_read();
    if((pi&7u)||(before&(SP_STATUS_HALTED|DMA_MASK))!=SP_STATUS_HALTED)failure("prep_state");
    *c=(launch){start,ready,sp0,issued,prev,sp1,end,before,after};
}

static unsigned check_words(unsigned addr,unsigned ref,unsigned size)
{
    const volatile uint64_t *a=(const volatile uint64_t *)unc(addr);
    const volatile uint64_t *b=(const volatile uint64_t *)unc(ref);
    unsigned errors=0;
    for(unsigned i=0;i<size/8;i++)errors+=a[i]!=b[i];
    return errors;
}

static void verify(trial *s,bool pair)
{
    s->carrier_bad=check_words(RING,EXPECTED,LIMIT-RING);
    s->guard_bad=diff(RING-GUARD,NULL,GUARD)+diff(LIMIT,NULL,GUARD);
    s->guard_bad+=diff(BOTH-GUARD,NULL,GUARD)+diff(PANEL1+GROUP_BYTES,NULL,GUARD);
    if(pair){
        s->panel_bad=diff(BOTH,paired_reference,PAIR_BYTES);
        s->guard_bad+=diff(BOTH+PAIR_BYTES,NULL,PANEL1+GROUP_BYTES-(BOTH+PAIR_BYTES));
    }else{
        s->guard_bad+=diff(BOTH,NULL,PANEL0-BOTH)+diff(PANEL0+GROUP_BYTES,NULL,PANEL1-PANEL0-GROUP_BYTES);
        for(unsigned j=0;j<2;j++)for(unsigned k=0;k<8;k++)for(unsigned p=0;p<4;p++)
            s->panel_bad+=diff(panel_at(j)+512*k+128*p,activation[4*j+p]+128*k,128);
    }
    for(unsigned p=0;p<ROWS;p++){
        unsigned r=row_at(p);
        s->out_bad+=check_words(r+OUT,GOLD+p*4*OUTPUTS,4*OUTPUTS);
        s->act_bad+=diff(r+ACT,activation[p],1024)+diff(r+SUMS,sums[p],32);
        s->guard_bad+=diff(r+OUT-GUARD,NULL,GUARD)+diff(r+SUMS+32,NULL,GUARD);
    }
    /* Last HAF M command consumed rows 4..7 and the original 192 tail. */
    memcpy(dmem+HEADER,desc[14][1]+HEADER,4096-HEADER);
    for(unsigned p=0;p<4;p++){
        memcpy(dmem+0xa20+p*128,activation[p+4]+128*7,128);
        memcpy(dmem+0xc20+p*128,answers[p+4]+128*5,128);
        memcpy(dmem+0xe20+p*104,sums[p+4],32);
    }
    memcpy(dmem+0x220,carrier+1024*41,1024);
    memcpy(dmem+0x620,carrier+1024*47,1024);
    memcpy(dmem+0xfd0,carrier+49152+8*47,8);
    put32(dmem+0xff0,0x620);put32(dmem+0xff4,0xe20+4*7);
    s->dmem_bad=inspect_sp(0,dmem,sizeof dmem);
    s->imem_bad=inspect_sp(4096,images[3].start,lengths[3]);
    s->ok=s->restored&&!(s->carrier_bad|s->out_bad|s->guard_bad|s->panel_bad|
                        s->act_bad|s->imem_bad|s->dmem_bad);
}

static void serial_read(trial *s,unsigned i)
{
    ingress(s->reads+i,pieces+serial[i]);
    *PI_STATUS=2;
    MEMORY_BARRIER();
}

static void measure(unsigned id)
{
    trial *s=record+id;
    bool pair=sequence[id]=='d';
    reset_trial(pair);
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
    unsigned next=0;
    while(next<10)serial_read(s,next++);
    s->pack0=count_read();
    if(pair)pack_eight(&s->pack);
    else{
        four(ROW0+ACT,PANEL0);
        four(ROW1+ACT,PANEL1);
    }
    s->pack1=count_read();
    for(unsigned n=0;n<SLABS;n++){
        observation *o=s->ops+n;
        bool eight=pair&&n<14;
        bracket(o,n,eight);
        if((o->idle&7u)||((o->first|o->at_sp)&4u))failure("pi_status");
        if(neighbor[n]!=CUTS){
            if(!(o->first&1u)||!(o->at_sp&1u))failure("missed_overlap");
        }else if((o->first|o->at_sp)&3u)failure("idle_busy");
        for(unsigned k=0;k<(eight?1u:2u);k++){
            const launch *cmd=o->cmd+k;
            if((cmd->before&(SP_STATUS_HALTED|DMA_MASK))!=SP_STATUS_HALTED||
               (cmd->after&(FINISHED|DMA_MASK))!=FINISHED)failure("sp_state");
        }
        *PI_STATUS=2;
        MEMORY_BARRIER();
        if(after[n]!=CUTS)serial_read(s,next++);
    }
    s->restored=restore_profile();
    masked=false;
    enable_interrupts();
    s->window=count_read()-start;
    s->saved=profile;
    if(next!=SERIAL || !s->restored)failure("restore");
    verify(s,pair);
}

static void command_row(unsigned id,unsigned n,unsigned k,unsigned image,const launch *c)
{
    debugf("HGS,CMD,id=%u,slab=%u,i=%u,imem=%u,setup0=%u,setup1=%u,sp0=%u,issued=%u,sp_prev=%u,sp1=%u,end=%u,"
           "before=0x%08x,after=0x%08x\n",id,n,k,lengths[image],c->setup0,c->setup1,c->sp0,c->issued,
           c->sp_prev,c->sp1,c->end,c->before,c->after);
}

static void report(unsigned id)
{
    trial *s=record+id;
    pipe_profile *p=&s->saved;
    bool pair=sequence[id]=='d';
    unsigned full0=s->reads[0].wall0,full1=s->ops[14].wall1;
    debugf("HGS,PROFILE,id=%u,mode=%s,boot=0x%08x,data=0x%08x,restored=0x%08x,fast_on=0x%08x,fast_end=0x%08x,fast_off=0x%08x,window=%u,ok=%u\n",
           id,pipe_profile_mode(),(unsigned)profile_boot,(unsigned)p->data,(unsigned)p->restored,
           (unsigned)p->fast_on,(unsigned)p->fast_end,(unsigned)p->fast_off,s->window,s->restored);
    debugf("HGS,CASE,id=%u,arm=%c,warmup=%u,full0=%u,pack0=%u,pack1=%u,full1=%u,reformat=%u,charged=%u,wall=%u,full=%u\n",
           id,sequence[id],id<2,full0,s->pack0,s->pack1,full1,s->pack1-s->pack0,full1-s->pack0,
           full1-s->ops[0].wall0,full1-full0);
    for(unsigned j=0;j<SERIAL;j++){
        serial_stamp *r=s->reads+j;
        debugf("HGS,READ,id=%u,piece=%u,wall0=%u,len0=%u,len1=%u,pi_prev=%u,pi1=%u,first=0x%08x,idle=0x%08x\n",
               id,serial[j],r->wall0,r->len0,r->len1,r->pi_prev,r->pi1,r->first,r->idle);
    }
    if(pair)command_row(id,SLABS,0,1,&s->pack);
    for(unsigned n=0;n<SLABS;n++){
        observation *o=s->ops+n;
        bool eight=pair&&n<14;
        debugf("HGS,SLAB,id=%u,slab=%u,piece=%u,wall0=%u,len0=%u,len1=%u,pi_prev=%u,pi1=%u,wall1=%u,"
               "first=0x%08x,at_sp=0x%08x,idle=0x%08x\n",
               id,n,neighbor[n],o->wall0,o->len0,o->len1,o->pi_prev,o->pi1,o->wall1,o->first,o->at_sp,o->idle);
        for(unsigned k=0;k<(eight?1u:2u);k++)
            command_row(id,n,k,n==14?3u:eight?2u:0u,o->cmd+k);
    }
    debugf("HGS,CHECK,id=%u,words=26624,out_bad=%u,carrier_bad=%u,panel_bad=%u,guard_bad=%u,act_bad=%u,dmem_bad=%u,imem_bad=%u,ok=%u\n",
           id,s->out_bad,s->carrier_bad,s->panel_bad,s->guard_bad,s->act_bad,s->dmem_bad,s->imem_bad,s->ok);
}

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("haidass_gate_sweep","hgs28r1");
    debug_init_isviewer();
    debug_init_usblog();
    t64_status_update(&(t64_status_data){.phase="Gate sweep"});
    *SP_STATUS=SP_WSTATUS_SET_HALT|SP_WSTATUS_CLEAR_INTR|SP_WSTATUS_CLEAR_SSTEP;
    MEMORY_BARRIER();
    if(!pipe_profile_init())failure("profile_init");
    debugf("HGS,BOOT,build=hgs28r1,memory=%u,schema=1,cases=14\n",(unsigned)get_memory_size());
    reserve();
    reference();
    debugf("HGS,PLAN,arms=%s,rows=8,k=512,outputs=3328,slabs=15,pi_reads=29,bytes=%u,row0=%u,row1=%u,pitch=%u,"
           "act=%u,sums=%u,out=%u,panel0=%u,panel1=%u,paired=%u\n",
           sequence,TOTAL,ROW0,ROW1,PITCH,ACT,SUMS,OUT,PANEL0,PANEL1,BOTH);
    for(unsigned i=0;i<CUTS;i++)
        debugf("HGS,CUT,piece=%u,original=%u,cart=%u,dest=%u,bytes=%u\n",i,pieces[i].original,
               pieces[i].rom,pieces[i].dest,pieces[i].bytes);
    unsigned errors=0,restored=1;
    for(unsigned i=0;i<CASES;i++){
        measure(i);
        errors+=!record[i].ok;
        restored&=record[i].restored;
    }
    for(unsigned i=0;i<CASES;i++)report(i);
    t64_status_update(&(t64_status_data){.phase="Done",.verification=errors?"FAIL":"PASS"});
    debugf("HGS,END,mode=%s,cases=14,errors=%u,restored=%u\n",pipe_profile_mode(),errors,restored);
    hold();
}
/* sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.147 */
