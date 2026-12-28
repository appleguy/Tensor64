/* The layout, oracle, four kernel images and profile enter/leave live in
 * the generated common portion. All reported values are raw Count ticks. */
typedef struct {
    unsigned setup0,setup1,sp0,issued,sp_prev,sp1,end,before,after;
} launch;
typedef struct {
    unsigned wall0,len0,len1,pi_prev,pi1,first,idle;
} serial_stamp;
typedef struct {
    serial_stamp pi;
    unsigned at_sp;
} joint;
typedef struct {
    unsigned pack0,pack1;
} conversion;
typedef struct {
    serial_stamp reads[INGRESS];
    joint active[JOINT];
    conversion pack[GROUPS];
    launch cmd[SLABS+1][GROUPS];
    pipe_profile profile;
    unsigned window,restored,ok;
    unsigned out_bad,carrier_bad,panel_bad,guard_bad,act_bad,dmem_bad,imem_bad;
} trial;

enum { GOLD=0x540000, EXPECTED=0x590000, DESC=0x620000 };
typedef uint8_t descriptors[GROUPS][4096];
static descriptors *const desc=(descriptors *)(uintptr_t)(0x80000000u+DESC);
_Static_assert(PANEL_END+GUARD<GOLD && GOLD+4*POSITIONS*OUTPUTS<EXPECTED,"reference extent");
_Static_assert(EXPECTED+LIMIT-RING<DESC && DESC+(SLABS+1)*sizeof(descriptors)<RING-GUARD,"lease");
static trial record[CASES];
static uint8_t original[POSITIONS][1024], corrections[POSITIONS][32];
static uint8_t transpose[GROUPS/2][PAIR_BYTES], dmem[4096];
static const unsigned lengths[]={1816,840,2320,1856};
#include "common.inc"

/* The references stay outside the measurement and are never DMA sources.
 * Leave the last four M outputs in answers for the final DMEM comparison. */
static void reference(void)
{
    if(!check_plan() || payload(panel)!=BYTES || requests(panel)!=417 ||
       sp_bytes(panel)!=90176 || payload(panel+1)!=49536)failure("plan");
    for(unsigned i=0;i<4;i++){
        if((unsigned)(images[i].end-images[i].start)!=lengths[i])failure("image");
        data_cache_hit_writeback((void *)images[i].start,lengths[i]);
    }
    for(unsigned k=0;k<HEADER;k+=4)put32(dmem+k,*(volatile uint32_t *)(0xa4000000u+k));
    for(unsigned n=0;n<SLABS;n++){
        first_row=n*224;
        geometry g=slab(n);
        for(unsigned b=0;b<GROUPS/2;b++){
            input_offset=block_offset[b];
            if(!fixture(&g))failure("overflow");
            if(!n){
                make_reference();
                memcpy(transpose[b],paired_reference,PAIR_BYTES);
            }
            for(unsigned p=0;p<ROWS;p++){
                unsigned row=b*ROWS+p;
                if(!n){
                    memcpy(original[row],activation[p],1024);
                    memcpy(corrections[row],sums[p],32);
                }
                seed(GOLD+row*4*OUTPUTS+n*PER_ROW,answers[p],128*g.strips);
            }
        }
        seed(EXPECTED+(g.base-RING),carrier,payload(&g));
    }
    for(unsigned j=gate_piece[SLABS];j<CUTS;j++){
        volatile uint8_t *dest=unc(EXPECTED+pieces[j].dest-RING);
        for(unsigned k=0;k<pieces[j].bytes;k++)dest[k]=down_byte(j,k);
    }
    MEMORY_BARRIER();
}

static void describe(unsigned n,unsigned i,bool paired)
{
    geometry g=slab(n==SLABS?0:n);
    uint8_t *h=desc[n][i];
    const unsigned constants[]={15,4096,256,16,paired?1u:0u,0,0,0};
    memset(h+HEADER,0xa5,4096-HEADER);
    for(unsigned k=0;k<8;k++)put16(h+0xfc0+2*k,constants[k]);
    put32(h+0xfd8,g.base);
    put32(h+0xfdc,paired?hrp(i):n==14?bases[i]+ACT:hpn(i));
    if(paired){
        for(unsigned p=0;p<ROWS;p++){
            put32(h+0xf20+4*p,position(4*i+p)+ACT);
            put32(h+0xf40+4*p,position(4*i+p)+g.out0);
        }
    }else{
        put32(h+0xfe0,bases[i]+SUMS);
        put32(h+0xfe4,bases[i]+g.out0);
    }
}

static void prepare(bool d)
{
    volatile uint64_t *ring=(volatile uint64_t *)unc(RING-GUARD);
    for(unsigned i=0;i<(LIMIT-RING+2*GUARD)/8;i++)ring[i]=UINT64_C(0xa5a5a5a5a5a5a5a5);
    seed(SCRATCH-GUARD,NULL,PANEL_END-SCRATCH+2*GUARD);
    for(unsigned p=0;p<POSITIONS;p++){
        unsigned r=position(p);
        seed(r+OUT-GUARD,NULL,4*OUTPUTS+GUARD);
        seed(r+ACT,original[p],1024);
        seed(r+SUMS,corrections[p],32);
        seed(r+SUMS+32,NULL,GUARD);
    }
    for(unsigned n=0;n<SLABS;n++){
        for(unsigned i=0;i<GROUPS;i+=step(d,n)){
            describe(n,i,d&&n<14);
            if(d&&!n)describe(SLABS,i,true);
        }
    }
    data_cache_hit_writeback(desc,(SLABS+1)*sizeof(descriptors));
    MEMORY_BARRIER();
}

static unsigned compare_words(unsigned addr,unsigned ref,unsigned size)
{
    const volatile uint64_t *a=(const volatile uint64_t *)unc(addr);
    const volatile uint64_t *b=(const volatile uint64_t *)unc(ref);
    unsigned bad=0;
    for(unsigned k=0;k<size/8;k++)bad+=a[k]!=b[k];
    return bad;
}

static void verify(trial *s,bool d)
{
    s->carrier_bad=compare_words(RING,EXPECTED,LIMIT-RING);
    s->guard_bad=diff(RING-GUARD,NULL,GUARD)+diff(LIMIT,NULL,GUARD)+diff(SCRATCH-GUARD,NULL,GUARD);
    unsigned start=SCRATCH;
    for(unsigned j=0;j<GROUPS;j+=step(d,0)){
        /* Original HPN scratch is in g1,g2,...,g5,g0 address order. */
        unsigned i=d?j:(j+1)%GROUPS;
        unsigned addr=d?hrp(i):hpn(i);
        s->guard_bad+=diff(start,NULL,addr-start);
        if(d)s->panel_bad+=diff(addr,transpose[i/2],PAIR_BYTES);
        else for(unsigned k=0;k<8;k++)for(unsigned p=0;p<4;p++)
            s->panel_bad+=diff(addr+512*k+128*p,original[4*i+p]+128*k,128);
        start=addr+(d?PAIR_BYTES:GROUP_BYTES);
    }
    s->guard_bad+=diff(start,NULL,PANEL_END+GUARD-start);
    for(unsigned p=0;p<POSITIONS;p++){
        unsigned r=position(p);
        s->out_bad+=compare_words(r+OUT,GOLD+p*4*OUTPUTS,4*OUTPUTS);
        s->act_bad+=diff(r+ACT,original[p],1024)+diff(r+SUMS,corrections[p],32);
        s->guard_bad+=diff(r+OUT-GUARD,NULL,GUARD)+diff(r+SUMS+32,NULL,GUARD);
    }
    memcpy(dmem+HEADER,desc[14][5]+HEADER,4096-HEADER);
    for(unsigned p=0;p<4;p++){
        memcpy(dmem+0xa20+p*128,original[20+p]+128*7,128);
        memcpy(dmem+0xc20+p*128,answers[p+4]+128*5,128);
        memcpy(dmem+0xe20+p*104,corrections[20+p],32);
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

/* A single return point for the idle, PI-active and RSP preparation cases.
 * Preserve the first observed endpoint even if the other engine runs longer.
 * No debug, verification or SD access occurs inside the owned window. */
static __attribute__((noinline,noclone))
void dispatch(launch *cmd,const uint8_t *header,unsigned image,joint *io,unsigned piece)
{
    unsigned wall0=0,len0=0,len1=0,first=0;
    const uint8_t *program=images[image].start;
    unsigned size=lengths[image];
    if(io){
        const cut *q=pieces+piece;
        unsigned dest=q->dest,cart=0x10000000u+q->rom,bytes=q->bytes-1;
        wall0=count_read();
        *PI_DRAM_ADDR=dest;
        *PI_CART_ADDR=cart;
        MEMORY_BARRIER();
        len0=count_read();
        *PI_WR_LEN=bytes;
        MEMORY_BARRIER();
        len1=count_read();
        first=*PI_STATUS;
    }
    unsigned setup0=count_read();
    upload(4096,program,size);
    upload(HEADER,header+HEADER,4096-HEADER);
    unsigned setup1=count_read();
    unsigned before=*SP_STATUS,at_sp=*PI_STATUS;
    unsigned sp0=count_read();
    *SP_PC=0;
    *SP_STATUS=SP_WSTATUS_CLEAR_HALT|SP_WSTATUS_CLEAR_BROKE|SP_WSTATUS_CLEAR_INTR|
               SP_WSTATUS_CLEAR_INTR_BREAK|SP_WSTATUS_CLEAR_SSTEP;
    MEMORY_BARRIER();
    unsigned issued=count_read();
    bool pi_done=!(at_sp&3u),sp_done=false;
    unsigned prev=pi_done?len1:setup1,pi1=sp0;
    unsigned sp_prev=issued,sp1=issued,after=before;
    do{
        unsigned pi=*PI_STATUS;
        unsigned sp=*SP_STATUS;
        unsigned stamp=count_read();
        if(stamp-setup0>TICKS_FROM_MS(250))failure("timeout");
        if((pi&4u)||(pi_done&&(pi&3u)))failure("pi_poll");
        if(!pi_done){
            if(pi&3u)prev=stamp;
            else {pi_done=true;pi1=stamp;}
        }
        if(!sp_done){
            if((sp&(FINISHED|DMA_MASK))==FINISHED){sp_done=true;sp1=stamp;after=sp;}
            else sp_prev=stamp;
        }
    }while(!sp_done||!pi_done);
    unsigned idle=*PI_STATUS;
    unsigned end=count_read();
    if((before&(SP_STATUS_HALTED|DMA_MASK))!=SP_STATUS_HALTED ||
       (after&(FINISHED|DMA_MASK))!=FINISHED)failure("sp_state");
    if((idle&7u)||(at_sp&4u)||(!io&&(at_sp&3u)))failure("pi_state");
    *cmd=(launch){setup0,setup1,sp0,issued,sp_prev,sp1,end,before,after};
    if(io){
        if((first&5u)!=1u || ((at_sp&3u)&&!(at_sp&1u)))failure("pi_issue");
        io->pi=(serial_stamp){wall0,len0,len1,prev,pi1,first,idle};
        io->at_sp=at_sp;
        *PI_STATUS=2;
        MEMORY_BARRIER();
    }
}

static unsigned image_of(bool d,unsigned n)
{
    return n==SLABS?1u:n==14?3u:d?2u:0u;
}

static void measure(unsigned id)
{
    trial *s=record+id;
    bool d=sequence[id]=='d';
    prepare(d);
    if(owned||!profile_pi_idle()||t64_pi_read()!=profile_boot)failure("pi_idle");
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
    for(unsigned j=0;j<INGRESS;j++){
        ingress(s->reads+j,pieces+j);
        *PI_STATUS=2;
        MEMORY_BARRIER();
    }
    for(unsigned n=0;n<SLABS;n++){
        for(unsigned i=0;i<GROUPS;i+=step(d,n)){
            if(!n){
                s->pack[i].pack0=count_read();
                if(d)dispatch(&s->cmd[SLABS][i],desc[SLABS][i],1,NULL,CUTS);
                else four(bases[i]+ACT,hpn(i));
                s->pack[i].pack1=count_read();
            }
            unsigned j=launch_at(d,n,i);
            joint *active=j==CUTS?NULL:&s->active[j-INGRESS];
            dispatch(&s->cmd[n][i],desc[n][i],image_of(d,n),active,j);
        }
    }
    s->restored=restore_profile();
    masked=false;
    enable_interrupts();
    s->window=count_read()-start;
    s->profile=profile;
    if(!s->restored)failure("restore");
    verify(s,d);
}

static void command_row(unsigned id,unsigned n,unsigned i)
{
    const launch *c=&record[id].cmd[n][i];
    unsigned imem=lengths[image_of(sequence[id]=='d',n)];
    debugf("HCG,CMD,id=%u,slab=%u,i=%u,imem=%u,setup0=%u,setup1=%u,sp0=%u,issued=%u,sp_prev=%u,sp1=%u,end=%u,"
           "before=0x%08x,after=0x%08x\n",id,n,i,imem,c->setup0,c->setup1,c->sp0,c->issued,
           c->sp_prev,c->sp1,c->end,c->before,c->after);
}

static void report(unsigned id)
{
    const trial *s=record+id;
    const pipe_profile *p=&s->profile;
    bool d=sequence[id]=='d';
    unsigned full0=s->reads[0].wall0,start=s->pack[0].pack0,full1=s->cmd[14][5].end;
    unsigned wide1=s->cmd[13][d?4:5].end,reformat=0;
    for(unsigned i=0;i<GROUPS;i+=step(d,0))reformat+=s->pack[i].pack1-s->pack[i].pack0;
    debugf("HCG,PROFILE,id=%u,mode=%s,boot=0x%08x,data=0x%08x,restored=0x%08x,fast_on=0x%08x,fast_end=0x%08x,fast_off=0x%08x,window=%u,ok=%u\n",
           id,pipe_profile_mode(),(unsigned)profile_boot,(unsigned)p->data,(unsigned)p->restored,
           (unsigned)p->fast_on,(unsigned)p->fast_end,(unsigned)p->fast_off,s->window,s->restored);
    debugf("HCG,CASE,id=%u,arm=%c,warmup=%u,full0=%u,start=%u,wide1=%u,full1=%u,reformat=%u,wide=%u,charged=%u,full=%u\n",
           id,sequence[id],id<2,full0,start,wide1,full1,reformat,wide1-start,full1-start,full1-full0);
    for(unsigned j=0;j<INGRESS;j++){
        const serial_stamp *r=s->reads+j;
        debugf("HCG,READ,id=%u,piece=%u,wall0=%u,len0=%u,len1=%u,pi_prev=%u,pi1=%u,first=0x%08x,idle=0x%08x\n",
               id,j,r->wall0,r->len0,r->len1,r->pi_prev,r->pi1,r->first,r->idle);
    }
    for(unsigned n=0;n<SLABS;n++){
        for(unsigned i=0;i<GROUPS;i+=step(d,n)){
            if(!n){
                debugf("HCG,PACK,id=%u,i=%u,pack0=%u,pack1=%u\n",id,i,s->pack[i].pack0,s->pack[i].pack1);
                if(d)command_row(id,SLABS,i);
            }
            unsigned j=launch_at(d,n,i);
            if(j!=CUTS){
                const joint *io=&s->active[j-INGRESS];
                const serial_stamp *r=&io->pi;
                debugf("HCG,PI,id=%u,slab=%u,i=%u,piece=%u,wall0=%u,len0=%u,len1=%u,pi_prev=%u,pi1=%u,"
                       "first=0x%08x,at_sp=0x%08x,idle=0x%08x\n",
                       id,n,i,j,r->wall0,r->len0,r->len1,r->pi_prev,r->pi1,r->first,io->at_sp,r->idle);
            }
            command_row(id,n,i);
        }
    }
    debugf("HCG,CHECK,id=%u,words=79872,out_bad=%u,carrier_bad=%u,panel_bad=%u,guard_bad=%u,act_bad=%u,dmem_bad=%u,imem_bad=%u,ok=%u\n",
           id,s->out_bad,s->carrier_bad,s->panel_bad,s->guard_bad,s->act_bad,s->dmem_bad,s->imem_bad,s->ok);
}


int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("haidass_consecutive_gate","hcg28r1");
    debug_init_isviewer();
    debug_init_usblog();
    t64_status_update(&(t64_status_data){.phase="Gate panels"});
    *SP_STATUS=SP_WSTATUS_SET_HALT|SP_WSTATUS_CLEAR_INTR|SP_WSTATUS_CLEAR_SSTEP;
    MEMORY_BARRIER();
    if(!pipe_profile_init())failure("profile_init");
    debugf("HCG,BOOT,build=hcg28r1,memory=%u,schema=1,cases=14\n",(unsigned)get_memory_size());
    reserve();
    reference();
    debugf("HCG,PLAN,arms=%s,rows=24,k=512,outputs=3328,slabs=15,pi_reads=29,bytes=%u,pitch=%u,act=%u,sums=%u,out=%u\n",
           sequence,TOTAL,PITCH,ACT,SUMS,OUT);
    for(unsigned i=0;i<GROUPS;i++)
        debugf("HCG,ROW,i=%u,base=%u,panel=%u,paired=%u\n",i,bases[i],hpn(i),hrp(i));
    for(unsigned j=0;j<CUTS;j++)
        debugf("HCG,CUT,piece=%u,original=%u,cart=%u,dest=%u,bytes=%u\n",j,pieces[j].original,
               pieces[j].rom,pieces[j].dest,pieces[j].bytes);
    unsigned errors=0,restored=1;
    for(unsigned id=0;id<CASES;id++){
        measure(id);
        errors+=!record[id].ok;
        restored&=record[id].restored;
    }
    for(unsigned id=0;id<CASES;id++)report(id);
    t64_status_update(&(t64_status_data){.phase="Done",.verification=errors?"FAIL":"PASS"});
    debugf("HCG,END,mode=%s,cases=14,errors=%u,restored=%u\n",pipe_profile_mode(),errors,restored);
    hold();
}
/* sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.169 */
