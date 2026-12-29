/* TBSB: scratch-only witness, installed Image C, fresh AUX on every boot.
 * All descriptors read an existing contiguous SD extent into cart SDRAM.
 * A stays immutable while B is filled. No communication during trials. */
enum { PAGE_B=0x12020000u, SPAN=204*512, GO=0x53444231u };
typedef struct {
    unsigned lba, sectors, skip, valid, sum, jobs, width[3], dest[3];
} source;
static const source examples[] = {
    {15864053,204,0,104448,13498844,3,{99,99,6},{1,105,210}},
    {15736517,145,224,73728,9217787,2,{128,17,0},{4,137,0}}
};
typedef struct { unsigned lo[16]; uint8_t bytes[SPAN]; unsigned hi[16]; } landing;
static _Alignas(64) landing ref, scratch;
typedef struct {
    unsigned start, posted, a_start, a_end, head, raw, shared_end, ready, hit, done;
    unsigned a_ticks, hit_ticks, polls, bad, sum, valid;
} record;
static record runs[8];
static unsigned guards[8], cfg, flags, after;

static unsigned target(const source *s, unsigned i)
{
    return PAGE_B+s->dest[i]*512;
}

static bool bounds(const landing *p, unsigned n)
{
    for (unsigned j=0;j<16;++j)
        if (p->lo[j]!=0xa5a5a5a5u || p->hi[j]!=0xa5a5a5a5u) return false;
    for (unsigned j=n;j<SPAN;++j)
        if (p->bytes[j]!=0xa5) return false;
    return true;
}

static bool cart_check(const source *s, bool save)
{
    for (unsigned i=0;i<=s->jobs;++i) {
        unsigned start=i ? target(s,i-1) : CART;
        unsigned end=start+512*(i ? s->width[i-1] : s->sectors);
        for (unsigned j=0;j<2;j++) {
            unsigned v=peek(j ? end : start-4);
            if (save) guards[2*i+j]=v;
            else if (guards[2*i+j]!=v) return false;
        }
    }
    return true;
}

static void prepare(landing *p)
{
    memset(p,0xa5,sizeof *p);
    data_cache_hit_writeback_invalidate(p->bytes,SPAN);
}

static bool read_a(const source *s, landing *p, record *r)
{
    for (unsigned i=0;i<2;i++) {
        trial t={0};
        unsigned count=i ? s->sectors-128 : 128;
        if (!payload(&t,p->bytes+i*65536,CART+i*65536,count*512)) return false;
        r->a_ticks+=t.idle-t.issue;
    }
    return true;
}

static bool read_b(const source *s, record *r, bool poison)
{
    unsigned used=0;
    for (unsigned i=0;i<s->jobs;++i) {
        unsigned skip=i ? 0 : s->skip;
        unsigned len=s->width[i]*512-skip;
        if (len>s->valid-used) len=s->valid-used;
        trial t={0};
        if (!payload(&t,scratch.bytes+used,target(s,i)+skip,len)) return false;
        r->hit_ticks+=t.idle-t.issue;
        used+=len;
    }
    if (used!=s->valid) return false;
    if (poison) {
        if (!bounds(&scratch,used)) return false;
        unsigned start=0;
        for(unsigned i=0;i<s->jobs;++i) {
            unsigned end=i+1==s->jobs ? used : start+s->width[i]*512-(i?0:s->skip);
            if (!memcmp(scratch.bytes+start,ref.bytes+s->skip+start,end-start)) return false;
            start=end;
        }
    }
    return true;
}

static bool head_done(const source *s, record *r)
{
    unsigned prev=0;
    for (;;) {
        unsigned v=peek(LIST), h=(v>>16)&63;
        ++r->polls;
        r->raw=v;
        if (!(v&ON) || (v&0x70000000u) || (v&63)!=s->jobs ||
            h<prev || h>s->jobs || stamp()-r->posted>TICKS_FROM_MS(1000)) return false;
        prev=h;
        if (h==s->jobs && !(v&BUSY)) { r->head=stamp(); return true; }
    }
}

static unsigned experiment(const source *s, record *r, bool overlap)
{
    unsigned at=s->lba+1;
    for (unsigned i=0;i<s->jobs;++i) {
        if (!stage_sd(at,target(s,i),s->width[i])) return 21;
        at+=s->width[i];
    }
    prepare(&scratch);
    record dummy={0};
    arm();
    bool ok=read_b(s,&dummy,true);
    disarm();
    if (!ok || !cart_check(s,false)) return 22;
    prepare(&scratch);
    if (peek(LIST)&(ON|BUSY)) retain(137);
    r->start=stamp();
    arm();
    poke(LIST,0x5353);
    ok=peek(LIST)==ON;
    if (ok) {
        at=s->lba;
        for (unsigned i=0;i<s->jobs;++i) {
            unsigned d=RING+16*i;
            poke(d,((s->width[i]-1)<<4)|5);
            poke(d+4,target(s,i)-0x10000000u);
            poke(d+8,s->width[i]*512);
            poke(d+12,at);
            at+=s->width[i];
        }
        poke(TAIL,s->jobs);
        r->posted=stamp();
        if (!overlap) ok=head_done(s,r);
        r->a_start=stamp();
        if (ok) ok=read_a(s,&scratch,r);
        r->a_end=stamp();
        if (ok && overlap) ok=head_done(s,r);
    }
    r->shared_end=stamp();
    /* Image C can fetch on an OFF edge with HEAD != TAIL. Never
     * cancel a partial ring. In particular retain on error or timeout. */
    unsigned drained=ON|(s->jobs<<16)|s->jobs;
    if (!ok || r->raw!=drained || peek(LIST)!=drained) retain(143);
    trial stop={0};
    stop_list(&stop);
    ok=ok && (peek(FAST)>>16)==0x5b06;
    disarm();
    if (!ok || !bounds(&scratch,s->sectors*512) ||
        memcmp(scratch.bytes,ref.bytes,s->sectors*512)) return 23;
    /* Warm PI uses only the already confirmed B slots, with list off. */
    prepare(&scratch);
    r->ready=stamp();
    arm();
    r->hit=stamp();
    ok=read_b(s,r,false);
    r->done=stamp();
    ok=ok && (peek(FAST)>>16)==0x5b06;
    disarm();
    if (!ok || !bounds(&scratch,s->valid) || !cart_check(s,false) ||
        memcmp(scratch.bytes,ref.bytes+s->skip,s->valid)) return 24;
    for(unsigned i=0;i<s->valid;i++) r->sum+=scratch.bytes[i];
    r->valid=s->valid;
    return r->sum==s->sum ? 0 : 25;
}

static unsigned execute(void)
{
    if ((peek(FAST)>>16)!=0x5b00 || (peek(LIST)&(ON|BUSY))) retain(138);
    if (!mapping(&cfg)) return 1;
    unsigned bad=0, init=0;
    if (!command_sc('i',0,1) || !command_sc('i',0,2) ||
        ((flags=peek(A1))&7)!=7 || !mapping(&init) || init!=cfg) bad=2;
    for (unsigned k=0;k<2 && !bad;k++) {
        const source *s=examples+k;
        if (!cart_check(s,true) || !stage_sd(s->lba,CART,s->sectors)) { bad=3; break; }
        prepare(&ref);
        record dummy={0};
        arm();
        bool ok=read_a(s,&ref,&dummy);
        disarm();
        if (!ok || !bounds(&ref,s->sectors*512)) { bad=4; break; }
        for (unsigned j=0;j<4 && !bad;j++) {
            record *r=&runs[4*k+j];
            bad=r->bad=experiment(s,r,j==1 || j==2);
        }
    }
    if (!command_sc('i',0,0)) retain(139);
    if (!mapping(&after) || cfg!=after) return 5;
    return bad;
}

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("sc64_sd_bytes","sdb28");
    debug_init_isviewer();
    debug_init_usblog();
    if (!sc64aux_ready()) {
        debugf("TBSB,NO_CART,issued=0\n");
        for (;;) { sc64aux_poll(); wait_ms(1); }
    }
    unsigned before=sc64aux_irq_count();
    debugf("TBSB,READY,aux=53444231\n");
    while (sc64aux_irq_count()==before || sc64aux_last_message()!=GO) wait_ms(1);
    *SP_STATUS=SP_WSTATUS_SET_HALT|SP_WSTATUS_CLEAR_INTR;
    require_idle();
    if (timing_tuple()!=BOOT) retain(140);
    bool ci=(C0_STATUS()&C0_INTERRUPT_CART)!=0;
    bool pi=(*(volatile uint32_t *)0xa430000cu&0x10u)!=0;
    set_CART_interrupt(0); set_PI_interrupt(0);
    if (C0_STATUS()&C0_INTERRUPT_CART) retain(141);
    epoch=sc64aux_pi_reset_count();
    origin=tbpt_count();
    unsigned bad=execute();
    require_idle();
    if (timing_tuple()!=BOOT || (peek(FAST)>>16)!=0x5b00 || (peek(LIST)&(ON|BUSY))) retain(142);
    set_PI_interrupt(pi); set_CART_interrupt(ci);
    if (sc64aux_pi_reset_count()!=epoch || timing_tuple()!=BOOT) bad=6;
    for (unsigned i=0;i<8;i++) {
        record *r=&runs[i];
        debugf("TBSB,CASE,i=%u,start=%u,post=%u,a0=%u,a1=%u,head=%u,raw=%08x,end=%u,ready=%u,hit=%u,done=%u\n",
               i,r->start,r->posted,r->a_start,r->a_end,r->head,r->raw,r->shared_end,r->ready,r->hit,r->done);
        debugf("TBSB,DATA,i=%u,pi=%u,warm=%u,polls=%u,bad=%u,sum=%u,bytes=%u\n",
               i,r->a_ticks,r->hit_ticks,r->polls,r->bad,r->sum,r->valid);
    }
    debugf("TBSB,STATE,c1=%u,after=%u,flags=%u,aux=%u\n",cfg,after,flags,(unsigned)sc64aux_ready());
    if (bad) debugf("TBSB,FAIL,reason=%u\n",bad);
    else debugf("TBSB,END,runs=8,bad=0,drain=1,release=1\n");
    t64_status_idle(NULL,"sc64_sd_bytes","sdb28",bad?"FAILED":"DONE");
    for (;;) { sc64aux_poll(); wait_ms(1); }
}
