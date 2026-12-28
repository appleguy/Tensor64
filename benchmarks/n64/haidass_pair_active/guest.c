/* Every case begins with a prebuilt panel and separate operand and PI
 * destinations. Lowercase controls suppress only the WR_LEN trigger. */
typedef struct {
    unsigned setup0,setup1,sp0,issued,sp_prev,sp1,end,before,after;
} launch;
typedef struct {
    launch cmd[2];
    unsigned wall0,len0,len1,pi_prev,pi1,wall1,first,at_sp,idle;
    unsigned carrier_bad,panel_bad,act_bad,out_bad,guard_bad,imem_bad,pi_bad,ok;
    unsigned restored,window;
    pipe_profile saved;
} observation;
static observation samples[CASES];
static _Alignas(16) uint8_t desc[3][4096];
static uint8_t preserved[HEADER];
static const unsigned lengths[]={1816,2320};

static void configure(unsigned site)
{
    const location *q=sites+site;
    first_row=q->slab*224;
    if(!valid_location(q)||!fixture(panel)||payload(panel)!=BYTES||
       requests(panel)!=417||sp_bytes(panel)!=90176)failure("site");
    make_reference();
    for(unsigned i=0;i<2;i++){
        if((unsigned)(images[i].end-images[i].start)!=lengths[i])failure("image");
        data_cache_hit_writeback((void *)images[i].start,lengths[i]);
    }
    for(unsigned i=0;i<HEADER;i+=4)put32(preserved+i,*(volatile uint32_t *)(0xa4000000u+i));
    for(unsigned i=0;i<3;i++){
        uint8_t *h=desc[i];
        bool eight=i==2;
        const unsigned k[]={15,4096,256,16,eight?1u:0u,0,0,0};
        memset(h+HEADER,0xa5,4096-HEADER);
        for(unsigned j=0;j<8;j++)put16(h+0xfc0+2*j,k[j]);
        put32(h+0xfd8,q->dram);
        put32(h+0xfdc,eight?BOTH:panel_at(i));
        if(eight){
            for(unsigned p=0;p<ROWS;p++){
                put32(h+0xf20+4*p,row_at(p)+ACT);
                put32(h+0xf40+4*p,row_at(p)+q->out);
            }
        }else{
            put32(h+0xfe0,row_at(4*i)+SUMS);
            put32(h+0xfe4,row_at(4*i)+q->out);
        }
    }
    data_cache_hit_writeback(desc,sizeof desc);
}

static void fill(unsigned addr,const uint8_t *src,unsigned size)
{
    seed(addr-GUARD,NULL,GUARD);
    seed(addr,src,size);
    seed(addr+size,NULL,GUARD);
}

static void prepare(const location *q,bool eight)
{
    fill(q->dram,carrier,BYTES);
    fill(q->dest,NULL,q->bytes);
    if(eight)fill(BOTH,paired_reference,PAIR_BYTES);
    else for(unsigned i=0;i<2;i++){
        fill(panel_at(i),NULL,GROUP_BYTES);
        for(unsigned k=0;k<8;k++)for(unsigned p=0;p<4;p++)
            seed(panel_at(i)+512*k+128*p,activation[4*i+p]+128*k,128);
    }
    for(unsigned p=0;p<ROWS;p++){
        unsigned r=row_at(p);
        seed(r+OUT-GUARD,NULL,ACT-OUT+GUARD);
        seed(r+ACT,activation[p],1024);
        seed(r+SUMS,sums[p],32);
        seed(r+SUMS+32,NULL,GUARD);
    }
    MEMORY_BARRIER();
}

static unsigned guard(unsigned addr,unsigned n)
{
    return diff(addr-GUARD,NULL,GUARD)+diff(addr+n,NULL,GUARD);
}

static void verify(observation *o,unsigned site,bool eight,bool active)
{
    const location *q=sites+site;
    o->carrier_bad=diff(q->dram,carrier,BYTES);
    o->guard_bad=guard(q->dram,BYTES)+guard(q->dest,q->bytes)+inspect_sp(0,preserved,HEADER);
    if(eight){
        o->panel_bad=diff(BOTH,paired_reference,PAIR_BYTES);
        o->guard_bad+=guard(BOTH,PAIR_BYTES);
    }else for(unsigned i=0;i<2;i++){
        o->guard_bad+=guard(panel_at(i),GROUP_BYTES);
        for(unsigned k=0;k<8;k++)for(unsigned p=0;p<4;p++)
            o->panel_bad+=diff(panel_at(i)+512*k+128*p,activation[4*i+p]+128*k,128);
    }
    for(unsigned p=0;p<ROWS;p++){
        unsigned r=row_at(p);
        o->out_bad+=diff(r+q->out,answers[p],PER_ROW);
        o->act_bad+=diff(r+ACT,activation[p],1024)+diff(r+SUMS,sums[p],32);
        /* Check every other output byte, including preceding and later slabs. */
        o->guard_bad+=diff(r+OUT-GUARD,NULL,q->out-OUT+GUARD);
        o->guard_bad+=diff(r+q->out+PER_ROW,NULL,ACT-q->out-PER_ROW);
        o->guard_bad+=diff(r+SUMS+32,NULL,GUARD);
    }
    o->imem_bad=inspect_sp(4096,images[eight].start,lengths[eight]);
    const volatile uint8_t *wire=unc(q->dest);
    for(unsigned i=0;i<q->bytes;i++)o->pi_bad+=wire[i]!=(active?expected_byte(site,i):0xa5);
    o->ok=o->restored&&!(o->carrier_bad|o->panel_bad|o->act_bad|o->out_bad|
                         o->guard_bad|o->imem_bad|o->pi_bad);
}

/* Common joint poll. Never join PI between c's two commands. If the final
 * SP finishes first, preserve its endpoint through the remaining PI samples. */
static __attribute__((noinline,noclone))
void bracket(observation *o,const location *q,bool eight,bool active)
{
    unsigned n=eight?1u:2u;
    const uint8_t *image=images[eight].start;
    unsigned size=lengths[eight];
    unsigned dest=q->dest,cart=0x10000000u+q->cart,wr_len=q->bytes-1;
    unsigned wall0=count_read();
    *PI_DRAM_ADDR=dest;
    *PI_CART_ADDR=cart;
    MEMORY_BARRIER();
    unsigned len0=count_read();
    if(active)*PI_WR_LEN=wr_len;
    MEMORY_BARRIER();
    unsigned len1=count_read();
    unsigned first=*PI_STATUS,at_sp=0;
    unsigned pi_prev=len1,pi1=len1;
    bool pi_done=!active;
    for(unsigned j=0;j<n;j++){
        const uint8_t *header=desc[eight?2:j]+HEADER;
        unsigned setup0=count_read();
        upload(4096,image,size);
        upload(HEADER,header,4096-HEADER);
        unsigned setup1=count_read();
        unsigned before=*SP_STATUS;
        unsigned pi_now=*PI_STATUS;
        if(!j)at_sp=pi_now;
        unsigned sp0=count_read();
        *SP_PC=0;
        *SP_STATUS=SP_WSTATUS_CLEAR_HALT|SP_WSTATUS_CLEAR_BROKE|SP_WSTATUS_CLEAR_INTR|
                   SP_WSTATUS_CLEAR_INTR_BREAK|SP_WSTATUS_CLEAR_SSTEP;
        MEMORY_BARRIER();
        unsigned issued=count_read(),sp_prev=issued,sp1=issued,after=before;
        if(!j&&active)pi_prev=issued;
        bool sp_done=false;
        do{
            unsigned pi=*PI_STATUS;
            unsigned sp=*SP_STATUS;
            unsigned stamp=count_read();
            if(stamp-wall0>TICKS_FROM_MS(250))failure("timeout");
            if((pi|pi_now)&4u)failure("pi_error");
            if((pi_done||!active)&&(pi&3u))failure("pi_busy");
            if(!pi_done){
                if(pi&3u)pi_prev=stamp;
                else {pi_done=true;pi1=stamp;}
            }
            if(!sp_done){
                if((sp&(FINISHED|DMA_MASK))==FINISHED){sp_done=true;sp1=stamp;after=sp;}
                else sp_prev=stamp;
            }
        }while(!sp_done||(j+1==n&&!pi_done));
        unsigned end=count_read();
        o->cmd[j]=(launch){setup0,setup1,sp0,issued,sp_prev,sp1,end,before,after};
    }
    unsigned idle=*PI_STATUS;
    unsigned wall1=count_read();
    o->wall0=wall0;o->len0=len0;o->len1=len1;o->wall1=wall1;
    o->pi_prev=pi_prev;o->pi1=pi1;o->first=first;o->at_sp=at_sp;o->idle=idle;
}

static void measure(unsigned id)
{
    observation *o=samples+id;
    unsigned site=id/PER_SITE;
    const location *q=sites+site;
    char arm=sequence[id%PER_SITE];
    bool active=arm<'a',eight=(arm|32)=='d';
    prepare(q,eight);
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
    bracket(o,q,eight,active);
    *PI_STATUS=2;
    MEMORY_BARRIER();
    o->restored=restore_profile();
    masked=false;
    enable_interrupts();
    o->window=count_read()-start;
    o->saved=profile;
    if(!o->restored)failure("restore");
    if((o->idle&7u)||((o->first|o->at_sp)&4u))failure("pi_status");
    if(active){
        if(!(o->first&1u)||!(o->at_sp&1u))failure("missed_overlap");
    }else if((o->first|o->at_sp)&3u)failure("idle_busy");
    for(unsigned j=0;j<(eight?1u:2u);j++){
        const launch *s=o->cmd+j;
        if((s->before&(SP_STATUS_HALTED|DMA_MASK))!=SP_STATUS_HALTED||
           (s->after&(FINISHED|DMA_MASK))!=FINISHED)failure("sp_status");
    }
    verify(o,site,eight,active);
}

static void report(unsigned id)
{
    observation *o=samples+id;
    pipe_profile *p=&o->saved;
    unsigned site=id/PER_SITE;
    char arm=sequence[id%PER_SITE];
    bool active=arm<'a',eight=(arm|32)=='d';
    unsigned n=eight?1u:2u,stop=o->cmd[n-1].sp1,work=stop-o->cmd[0].setup0;
    unsigned tail=o->pi1-o->wall0>stop-o->wall0?o->pi1-stop:0;
    debugf("HRA,PROFILE,id=%u,mode=%s,boot=0x%08x,data=0x%08x,restored=0x%08x,fast_on=0x%08x,fast_end=0x%08x,fast_off=0x%08x,window=%u,ok=%u\n",
           id,pipe_profile_mode(),(unsigned)profile_boot,(unsigned)p->data,(unsigned)p->restored,
           (unsigned)p->fast_on,(unsigned)p->fast_end,(unsigned)p->fast_off,o->window,o->restored);
    debugf("HRA,CASE,id=%u,site=%u,arm=%c,warmup=%u,active=%u,commands=%u,wall0=%u,len0=%u,len1=%u,"
           "pi_prev=%u,pi1=%u,wall1=%u,wall=%u,work=%u,tail=%u\n",
           id,site,arm,id%PER_SITE<4,active,n,o->wall0,o->len0,o->len1,o->pi_prev,o->pi1,o->wall1,
           o->wall1-o->wall0,work,tail);
    debugf("HRA,IO,id=%u,first=0x%08x,at_sp=0x%08x,idle=0x%08x,wr_len=%u\n",
           id,o->first,o->at_sp,o->idle,active?sites[site].bytes-1:0);
    for(unsigned j=0;j<n;j++){
        launch *s=o->cmd+j;
        debugf("HRA,CMD,id=%u,i=%u,imem=%u,setup0=%u,setup1=%u,sp0=%u,issued=%u,sp_prev=%u,sp1=%u,end=%u,"
               "before=0x%08x,after=0x%08x\n",
               id,j,lengths[eight],s->setup0,s->setup1,s->sp0,s->issued,s->sp_prev,s->sp1,s->end,s->before,s->after);
    }
    debugf("HRA,CHECK,id=%u,words=1792,carrier_bad=%u,panel_bad=%u,act_bad=%u,out_bad=%u,guard_bad=%u,imem_bad=%u,pi_bad=%u,ok=%u\n",
           id,o->carrier_bad,o->panel_bad,o->act_bad,o->out_bad,o->guard_bad,o->imem_bad,o->pi_bad,o->ok);
}

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("haidass_pair_active","hra28r1");
    debug_init_isviewer();
    debug_init_usblog();
    t64_status_update(&(t64_status_data){.phase="Pair with active PI"});
    *SP_STATUS=SP_WSTATUS_SET_HALT|SP_WSTATUS_CLEAR_INTR|SP_WSTATUS_CLEAR_SSTEP;
    MEMORY_BARRIER();
    if(!pipe_profile_init())failure("profile_init");
    debugf("HRA,BOOT,build=hra28r1,memory=%u,schema=1,cases=56\n",(unsigned)get_memory_size());
    reserve();
    debugf("HRA,PLAN,arms=%s,rows=8,outputs=224,k=512,bytes=%u,row0=%u,row1=%u,act=%u,sums=%u,pitch=%u,"
           "panel0=%u,panel1=%u,paired=%u\n",sequence,BYTES,ROW0,ROW1,ACT,SUMS,PITCH,PANEL0,PANEL1,BOTH);
    for(unsigned i=0;i<SITES;i++){
        const location *q=sites+i;
        debugf("HRA,MAP,site=%u,slab=%u,dram=%u,out=%u,original=%u,cart=%u,dest=%u,pi_bytes=%u\n",
               i,q->slab,q->dram,q->out,q->original,q->cart,q->dest,q->bytes);
    }
    unsigned errors=0,restored=1;
    for(unsigned id=0;id<CASES;id++){
        if(!(id%PER_SITE))configure(id/PER_SITE);
        measure(id);
        errors+=!samples[id].ok;
        restored&=samples[id].restored;
    }
    for(unsigned id=0;id<CASES;id++)report(id);
    t64_status_update(&(t64_status_data){.phase="Done",.verification=errors?"FAIL":"PASS"});
    debugf("HRA,END,mode=%s,cases=56,errors=%u,restored=%u\n",pipe_profile_mode(),errors,restored);
    hold();
}
/* sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.130 */
