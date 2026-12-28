/* Every case starts with the same seeded first gate/up slab and eight
 * pitched rows. No cartridge request enters the measurement window. */
typedef struct {
    unsigned setup0,setup1,sp0,issued,sp_prev,sp1,end,before,after,pi0,pi1;
} command;
typedef struct {
    command cmd[2];
    pipe_profile restore;
    unsigned pack0,pack1,window,restored;
    unsigned carrier_bad,panel_bad,act_bad,out_bad,guard_bad,imem_bad,ok;
} sample;
static sample result[CASES];
static _Alignas(16) uint8_t headers[4][4096];
static uint8_t reserved[HEADER];
static const unsigned sizes[]={1816,840,2320};
static unsigned image_id(bool pair,unsigned i){return pair?i+1:0;}

static void configure(void)
{
    if(!fixture(panel)||panel->base!=CURRENT||payload(panel)!=BYTES||
       requests(panel)!=417||sp_bytes(panel)!=90176)failure("geometry");
    make_reference();
    for(unsigned i=0;i<3;i++){
        if((unsigned)(images[i].end-images[i].start)!=sizes[i])failure("imem_length");
        data_cache_hit_writeback((void *)images[i].start,sizes[i]);
    }
    for(unsigned i=0;i<HEADER;i+=4)put32(reserved+i,*(volatile uint32_t *)(0xa4000000u+i));
    /* The descriptor tables are static across every paired trial. Both
       commands re-upload all 3552 non-reserved bytes and all image bytes. */
    for(unsigned i=0;i<4;i++){
        bool pair=i>=2;
        uint8_t *h=headers[i];
        memset(h+HEADER,0xa5,4096-HEADER);
        const unsigned constants[]={15,4096,256,16,pair?1u:0u,0,0,0};
        for(unsigned j=0;j<8;j++)put16(h+0xfc0+2*j,constants[j]);
        put32(h+0xfd8,CURRENT);
        put32(h+0xfdc,pair?BOTH:panel_at(i));
        if(pair){
            for(unsigned p=0;p<ROWS;p++){
                put32(h+0xf20+4*p,row_at(p)+ACT);
                put32(h+0xf40+4*p,row_at(p)+OUT);
            }
        }else{
            put32(h+0xfe0,row_at(4*i)+SUMS);
            put32(h+0xfe4,row_at(4*i)+OUT);
        }
    }
    data_cache_hit_writeback(headers,sizeof headers);
}

static void arrange(bool pair)
{
    seed(CURRENT-GUARD,NULL,GUARD);
    seed(CURRENT,carrier,BYTES);
    seed(CURRENT+BYTES,NULL,GUARD);
    if(pair)seed(BOTH-GUARD,NULL,PAIR_BYTES+2*GUARD);
    else for(unsigned i=0;i<2;i++)seed(panel_at(i)-GUARD,NULL,GROUP_BYTES+2*GUARD);
    for(unsigned p=0;p<ROWS;p++){
        unsigned r=row_at(p);
        seed(r+OUT-GUARD,NULL,PER_ROW+2*GUARD);
        seed(r+ACT-GUARD,NULL,GUARD);
        seed(r+ACT,activation[p],1024);
        seed(r+SUMS,sums[p],32);
        seed(r+SUMS+32,NULL,GUARD);
    }
    MEMORY_BARRIER();
}

/* Same uncached LD/SD loop and panel order as HPN D, once per group. */
static __attribute__((noinline,noclone))
void four(unsigned source,unsigned dest)
{
    for(unsigned k=0;k<8;k++)for(unsigned r=0;r<4;r++){
        const volatile uint64_t *s=(const volatile uint64_t *)unc(source+PITCH*r+128*k);
        volatile uint64_t *d=(volatile uint64_t *)unc(dest+512*k+128*r);
        for(unsigned j=0;j<16;j++)d[j]=s[j];
    }
    MEMORY_BARRIER();
}

static __attribute__((noinline,noclone))
void launch(command *c,unsigned image,unsigned header)
{
    const uint8_t *code=images[image].start,*data=headers[header]+HEADER;
    unsigned length=sizes[image];
    unsigned pi0=*PI_STATUS;
    unsigned start=count_read();
    upload(4096,code,length);
    upload(HEADER,data,4096-HEADER);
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
        if(sp1-start>TICKS_FROM_MS(250))failure("sp_timeout");
        if((after&(FINISHED|DMA_MASK))==FINISHED)break;
        prev=sp1;
    }
    unsigned pi1=*PI_STATUS;
    unsigned end=count_read();
    if((pi0|pi1)&7u)failure("pi_state");
    if((before&(SP_STATUS_HALTED|DMA_MASK))!=SP_STATUS_HALTED)failure("sp_state");
    *c=(command){start,ready,sp0,issued,prev,sp1,end,before,after,pi0,pi1};
}

static unsigned fences(unsigned address,unsigned length)
{
    return diff(address-GUARD,NULL,GUARD)+diff(address+length,NULL,GUARD);
}

static void verify(sample *s,bool pair)
{
    s->carrier_bad=diff(CURRENT,carrier,BYTES);
    s->guard_bad=fences(CURRENT,BYTES)+inspect_sp(0,reserved,HEADER);
    if(pair){
        s->panel_bad=diff(BOTH,paired_reference,PAIR_BYTES);
        s->guard_bad+=fences(BOTH,PAIR_BYTES);
    }else for(unsigned i=0;i<2;i++){
        s->guard_bad+=fences(panel_at(i),GROUP_BYTES);
        for(unsigned k=0;k<8;k++)for(unsigned p=0;p<4;p++)
            s->panel_bad+=diff(panel_at(i)+512*k+128*p,activation[4*i+p]+128*k,128);
    }
    for(unsigned p=0;p<ROWS;p++){
        unsigned r=row_at(p);
        s->act_bad+=diff(r+ACT,activation[p],1024)+diff(r+SUMS,sums[p],32);
        s->out_bad+=diff(r+OUT,answers[p],PER_ROW);
        s->guard_bad+=fences(r+OUT,PER_ROW)+fences(r+ACT,1056);
    }
    unsigned last=image_id(pair,1);
    s->imem_bad=inspect_sp(4096,images[last].start,sizes[last]);
    s->ok=s->restored&&!(s->carrier_bad|s->panel_bad|s->act_bad|s->out_bad|s->guard_bad|s->imem_bad);
}

static void measure(unsigned id)
{
    sample *s=result+id;
    bool pair=sequence[id]=='d';
    arrange(pair);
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
    unsigned pack0=count_read();
    if(pair)launch(s->cmd,1,2);
    else{
        four(ROW0+ACT,PANEL0);
        four(ROW1+ACT,PANEL1);
    }
    unsigned pack1=count_read();
    if(pair)launch(s->cmd+1,2,3);
    else{
        launch(s->cmd,0,0);
        launch(s->cmd+1,0,1);
    }
    s->pack0=pack0;s->pack1=pack1;
    *PI_STATUS=2;
    MEMORY_BARRIER();
    s->restored=restore_profile();
    masked=false;
    enable_interrupts();
    s->window=count_read()-start;
    s->restore=profile;
    if(!s->restored)failure("restore");
    verify(s,pair);
}

static void report(unsigned id)
{
    bool pair=sequence[id]=='d';
    sample *s=result+id;
    pipe_profile *p=&s->restore;
    unsigned first=s->cmd[pair?1:0].setup0,last=s->cmd[1].end;
    debugf("HRP,PROFILE,id=%u,mode=%s,boot=0x%08x,data=0x%08x,restored=0x%08x,fast_on=0x%08x,fast_end=0x%08x,fast_off=0x%08x,window=%u,ok=%u\n",
           id,pipe_profile_mode(),(unsigned)profile_boot,(unsigned)p->data,(unsigned)p->restored,
           (unsigned)p->fast_on,(unsigned)p->fast_end,(unsigned)p->fast_off,s->window,s->restored);
    debugf("HRP,CASE,id=%u,arm=%c,warmup=%u,pack0=%u,pack1=%u,first=%u,last=%u,commands=%u,charged=%u,wall=%u\n",
           id,sequence[id],id<2,s->pack0,s->pack1,first,last,pair?1u:2u,last-s->pack0,last-first);
    for(unsigned j=0;j<2;j++){
        command *c=s->cmd+j;
        debugf("HRP,CMD,id=%u,i=%u,kind=%c,imem=%u,setup0=%u,setup1=%u,sp0=%u,issued=%u,sp_prev=%u,sp1=%u,end=%u,"
               "before=0x%08x,after=0x%08x,pi0=0x%08x,pi1=0x%08x\n",
               id,j,pair&&!j?'p':'r',sizes[image_id(pair,j)],c->setup0,c->setup1,c->sp0,
               c->issued,c->sp_prev,c->sp1,c->end,c->before,c->after,c->pi0,c->pi1);
    }
    debugf("HRP,CHECK,id=%u,words=1792,carrier_bad=%u,panel_bad=%u,act_bad=%u,out_bad=%u,guard_bad=%u,imem_bad=%u,ok=%u\n",
           id,s->carrier_bad,s->panel_bad,s->act_bad,s->out_bad,s->guard_bad,s->imem_bad,s->ok);
}

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("haidass_row_pair","hrp28r1");
    debug_init_isviewer();
    debug_init_usblog();
    t64_status_update(&(t64_status_data){.phase="Eight-row gate pair"});
    *SP_STATUS=SP_WSTATUS_SET_HALT|SP_WSTATUS_CLEAR_INTR|SP_WSTATUS_CLEAR_SSTEP;
    MEMORY_BARRIER();
    if(!pipe_profile_init())failure("profile_init");
    debugf("HRP,BOOT,build=hrp28r1,memory=%u,schema=1,cases=14\n",(unsigned)get_memory_size());
    reserve();
    configure();
    debugf("HRP,PLAN,arms=%s,rows=8,outputs=224,k=512,dram=%u,bytes=%u,row0=%u,row1=%u,act=%u,sums=%u,out=%u,"
           "pitch=%u,panel0=%u,panel1=%u,paired=%u\n",sequence,CURRENT,BYTES,ROW0,ROW1,ACT,SUMS,OUT,PITCH,PANEL0,PANEL1,BOTH);
    unsigned errors=0,restored=1;
    for(unsigned id=0;id<CASES;id++){
        measure(id);
        errors+=!result[id].ok;
        restored&=result[id].restored;
    }
    for(unsigned id=0;id<CASES;id++)report(id);
    t64_status_update(&(t64_status_data){.phase="Done",.verification=errors?"FAIL":"PASS"});
    debugf("HRP,END,mode=%s,cases=14,errors=%u,restored=%u\n",pipe_profile_mode(),errors,restored);
    hold();
}
/* sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.116 */
