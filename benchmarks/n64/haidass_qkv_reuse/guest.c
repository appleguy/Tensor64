/* The generator inserts the exact HPN poll/pack routines, PI profile,
   pinned images, and signed HAF fixture above this matrix driver. */
enum { ORACLE=0x530000 };
_Static_assert(ORACLE>PANEL+6*13312 && ORACLE+TOTAL<CURRENT-GUARD,"verification space");
typedef struct {
    observation ingress[2], command[SLABS], check;
} matrix_run;
static matrix_run results[CASES];
static _Alignas(16) uint8_t headers[SLABS][4096];
static uint8_t gold[ROWS][OUT_BYTES];

static void reference(void)
{
    /* Verification-only space in the lease. No oracle reads in a bracket.
       Leave the last slab's bytes and sums live to inspect final DMEM. */
    for(unsigned i=0;i<SLABS;i++){
        geometry g=slab(i);
        first_row=i*224;
        if(!fixture(&g))failure("fixture");
        seed(ORACLE+i*BYTES,carrier,payload(&g));
        for(unsigned p=0;p<ROWS;p++)
            memcpy(gold[p]+896*i,answers[p],128*g.strips);
    }
    for(unsigned i=0;i<3;i++){
        unsigned n=(unsigned)(images[i].end-images[i].start);
        const unsigned sizes[]={1840,1816,1856};
        if(n!=sizes[i])failure("imem_size");
        data_cache_hit_writeback((void *)images[i].start,n);
    }
}

static void prepare_matrix(bool packed)
{
    seed(CURRENT-GUARD,NULL,GUARD);
    seed(CURRENT+TOTAL,NULL,GUARD);
    volatile uint64_t *u=(volatile uint64_t *)unc(CURRENT);
    for(unsigned i=0;i<TOTAL/8;i++)u[i]=UINT64_C(0xa5a5a5a5a5a5a5a5);
    seed(PANEL-GUARD,NULL,PANEL_BYTES+2*GUARD);
    for(unsigned p=0;p<ROWS;p++){
        unsigned d=p*PITCH;
        seed(ALT_OUT+d-GUARD,NULL,OUT_BYTES+2*GUARD);
        seed(ALT_ACT+d-GUARD,NULL,GUARD);
        seed(ALT_ACT+d,activation[p],1024);
        seed(ALT_SUM+d,sums[p],32);
        seed(ALT_SUM+d+32,NULL,GUARD);
    }
    for(unsigned i=0;i<HEADER;i+=4)put32(dmem+i,*(volatile uint32_t *)(0xa4000000u+i));
    for(unsigned i=0;i<SLABS;i++){
        uint8_t *h=headers[i];
        geometry g=slab(i);
        memset(h+HEADER,0xa5,4096-HEADER);
        const unsigned c[]={15,4096,256,16,0,0,0,0};
        for(unsigned k=0;k<8;k++)put16(h+0xfc0+2*k,c[k]);
        put32(h+0xfd8,g.base);
        put32(h+0xfdc,packed && i<6 ? PANEL : ALT_ACT);
        put32(h+0xfe0,ALT_SUM);
        put32(h+0xfe4,g.out0);
    }
    data_cache_hit_writeback(headers,sizeof headers);
    MEMORY_BARRIER();
}

static void verify_matrix(matrix_run *run,bool packed)
{
    observation *o=&run->check;
    const volatile uint64_t *live=(const volatile uint64_t *)unc(CURRENT);
    const volatile uint64_t *expected=(const volatile uint64_t *)unc(ORACLE);
    for(unsigned i=0;i<TOTAL/8;i++)o->carrier_bad+=live[i]!=expected[i];
    o->guard_bad=diff(CURRENT-GUARD,NULL,GUARD)+diff(CURRENT+TOTAL,NULL,GUARD);
    o->panel_bad=check_panel(packed);
    memcpy(dmem+HEADER,headers[6]+HEADER,4096-HEADER);
    for(unsigned row=0;row<ROWS;row++){
        unsigned d=row*PITCH;
        o->out_bad+=diff(ALT_OUT+d,gold[row],OUT_BYTES);
        o->act_bad+=diff(ALT_ACT+d,activation[row],1024)+diff(ALT_SUM+d,sums[row],32);
        o->guard_bad+=diff(ALT_ACT+d-GUARD,NULL,GUARD)+diff(ALT_SUM+d+32,NULL,GUARD);
        o->guard_bad+=diff(ALT_OUT+d-GUARD,NULL,GUARD)+diff(ALT_OUT+d+OUT_BYTES,NULL,GUARD);
        memcpy(dmem+0xa20+row*128,activation[row]+128*7,128);
        memcpy(dmem+0xc20+row*128,answers[row]+128*5,128);
        memcpy(dmem+0xe20+row*104,sums[row],32);
    }
    memcpy(dmem+0x220,carrier+1024*41,1024);
    memcpy(dmem+0x620,carrier+1024*47,1024);
    memcpy(dmem+0xfd0,carrier+49152+8*47,8);
    put32(dmem+0xff0,0x620);put32(dmem+0xff4,0xe20+4*7);
    o->dmem_bad=inspect_sp(0,dmem,sizeof dmem);
    o->imem_bad=inspect_sp(4096,images[2].start,1856);
    o->ok=o->restored && !(o->carrier_bad|o->out_bad|o->guard_bad|o->act_bad|
                            o->panel_bad|o->dmem_bad|o->imem_bad);
}

static __attribute__((noinline,noclone))
void ingress(observation *o,const cut *q)
{
    unsigned wall0=count_read();
    *PI_DRAM_ADDR=q->dest;
    *PI_CART_ADDR=0x10000000u+q->rom;
    MEMORY_BARRIER();
    unsigned len0=count_read();
    *PI_WR_LEN=q->bytes-1;
    MEMORY_BARRIER();
    unsigned len1=count_read();
    unsigned first=*PI_STATUS,prev=len1,pi1,idle;
    do{
        idle=*PI_STATUS;
        pi1=count_read();
        if((idle|first)&4u)failure("ingress_pi");
        if(pi1-wall0>TICKS_FROM_MS(250))failure("ingress_timeout");
        if(idle&3u)prev=pi1;
    }while(idle&3u);
    if(!(first&1u))failure("ingress_first");
    o->wall0=wall0;o->len0=len0;o->len1=len1;
    o->pi_prev=prev;o->pi1=pi1;o->first=first;o->idle=idle;
}

static void measure(unsigned index)
{
    matrix_run *run=results+index;
    observation *check=&run->check;
    bool packed=sequence[index]=='D';
    prepare_matrix(packed);
    const program *steps[SLABS];
    for(unsigned i=0;i<SLABS;i++){
        steps[i]=images+(i==6?2u:(unsigned)packed);
        run->command[i].bytes=(unsigned)(steps[i]->end-steps[i]->start);
    }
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
    for(unsigned i=0;i<2;i++){
        ingress(&run->ingress[i],&pieces[i]);
        *PI_STATUS=2;
        MEMORY_BARRIER();
    }
    unsigned pack0=count_read(),pack1=pack0;
    if(packed){pack_rows();pack1=count_read();}
    MEMORY_BARRIER();
    for(unsigned i=0;i<SLABS;i++){
        observation *o=&run->command[i];
        bool active=i+2<CUTS;
        bracket(o,steps[i]->start,headers[i],active?pieces+i+2:NULL);
        if((o->idle&7u)||((o->first|o->at_sp)&4u))failure("pi_state");
        if(active){
            if(!(o->first&1u)||!(o->at_sp&1u))failure("overlap");
        }else if((o->first|o->at_sp)&3u)failure("tail_busy");
        if((o->sp_before&(SP_STATUS_HALTED|DMA_MASK))!=SP_STATUS_HALTED ||
           (o->sp_after&(FINISHED|DMA_MASK))!=FINISHED)failure("sp_state");
        *PI_STATUS=2;
        MEMORY_BARRIER();
    }
    check->pack0=pack0;check->pack1=pack1;
    check->restored=restore_profile();
    masked=false;
    enable_interrupts();
    check->window=count_read()-start;
    check->restore=profile;
    if(!check->restored)failure("restore");
    verify_matrix(run,packed);
}

static void report(unsigned i)
{
    matrix_run *run=results+i;
    observation *c=&run->check;
    pipe_profile *p=&c->restore;
    unsigned full0=run->ingress[0].wall0,full1=run->command[6].wall1;
    debugf("HQR,PROFILE,id=%u,mode=%s,boot=0x%08x,data=0x%08x,restored=0x%08x,fast_on=0x%08x,fast_end=0x%08x,fast_off=0x%08x,window=%u,ok=%u\n",
           i,pipe_profile_mode(),(unsigned)profile_boot,(unsigned)p->data,(unsigned)p->restored,
           (unsigned)p->fast_on,(unsigned)p->fast_end,(unsigned)p->fast_off,c->window,c->restored);
    debugf("HQR,CASE,id=%u,arm=%c,warmup=%u,full0=%u,pack0=%u,pack1=%u,full1=%u,reformat=%u,charged=%u,wall=%u,full=%u\n",
           i,sequence[i],i<2,full0,c->pack0,c->pack1,full1,c->pack1-c->pack0,
           full1-c->pack0,full1-run->command[0].wall0,full1-full0);
    for(unsigned j=0;j<2;j++){
        observation *o=&run->ingress[j];
        debugf("HQR,READ,id=%u,piece=%u,wall0=%u,len0=%u,len1=%u,pi_prev=%u,pi1=%u,first=0x%08x,idle=0x%08x\n",
               i,j,o->wall0,o->len0,o->len1,o->pi_prev,o->pi1,o->first,o->idle);
    }
    for(unsigned j=0;j<SLABS;j++){
        observation *o=&run->command[j];
        unsigned req=j==6?358:(sequence[i]=='C'?368:200);
        debugf("HQR,STAMP,id=%u,slab=%u,wall0=%u,len0=%u,len1=%u,setup0=%u,setup1=%u,sp0=%u,issued=%u,pi_prev=%u,pi1=%u,sp_prev=%u,sp1=%u,wall1=%u\n",
               i,j,o->wall0,o->len0,o->len1,o->setup0,o->setup1,o->sp0,o->issued,o->pi_prev,o->pi1,o->sp_prev,o->sp1,o->wall1);
        debugf("HQR,IO,id=%u,slab=%u,imem=%u,requests=%u,piece=%u,wr_len=%u,first=0x%08x,at_sp=0x%08x,idle=0x%08x,before=0x%08x,after=0x%08x\n",
               i,j,o->bytes,req,j+2,j<6?pieces[j+2].bytes-1:0,o->first,o->at_sp,o->idle,o->sp_before,o->sp_after);
    }
    debugf("HQR,CHECK,id=%u,words=6144,out_bad=%u,carrier_bad=%u,panel_bad=%u,guard_bad=%u,act_bad=%u,dmem_bad=%u,imem_bad=%u,ok=%u\n",
           i,c->out_bad,c->carrier_bad,c->panel_bad,c->guard_bad,c->act_bad,c->dmem_bad,c->imem_bad,c->ok);
}

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("haidass_qkv_reuse","hqr28r1");
    debug_init_isviewer();
    debug_init_usblog();
    t64_status_update(&(t64_status_data){.phase="Four-row QKV reuse"});
    *SP_STATUS=SP_WSTATUS_SET_HALT|SP_WSTATUS_CLEAR_INTR|SP_WSTATUS_CLEAR_SSTEP;
    MEMORY_BARRIER();
    if(!pipe_profile_init())failure("profile_init");
    debugf("HQR,BOOT,build=hqr28r1,memory=%u,schema=1,cases=14\n",(unsigned)get_memory_size());
    reserve();
    if(!valid_matrix())failure("layout");
    reference();
    debugf("HQR,PLAN,arms=%s,rows=4,k=512,outputs=1536,slabs=7,pi_reads=8,bytes=396288,"
           "act=%u,sums=%u,out=%u,pitch=26880,panel=%u,base=%u\n",sequence,ALT_ACT,ALT_SUM,ALT_OUT,PANEL,CURRENT);
    for(unsigned i=0;i<CUTS;i++){
        const cut *q=&pieces[i];
        debugf("HQR,CUT,piece=%u,slab=%u,cart=0x%08x,dest=%u,bytes=%u\n",
               i,q->slab,0x10000000u+q->rom,q->dest,q->bytes);
    }
    unsigned errors=0,restored=1;
    for(unsigned i=0;i<CASES;i++){
        measure(i);
        errors+=!results[i].check.ok;
        restored&=results[i].check.restored;
    }
    for(unsigned i=0;i<CASES;i++)report(i);
    t64_status_update(&(t64_status_data){.phase="Done",.verification=errors?"FAIL":"PASS"});
    debugf("HQR,END,mode=%s,cases=14,errors=%u,restored=%u\n",pipe_profile_mode(),errors,restored);
    hold();
}
/* sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.102 */
