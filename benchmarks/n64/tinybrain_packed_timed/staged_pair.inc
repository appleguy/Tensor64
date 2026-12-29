/* Two mapped descriptors. HEAD=1 releases gate. HEAD=2 releases up.
 * RDRAM landings, outputs and oracle pages are disjoint until the final audit. */
static _Alignas(64) __typeof__(stage) second;
static _Alignas(64) __typeof__(result) second_result;
static _Alignas(64) image audit_image;
static trial up_log[RUNS];

static void descriptor(unsigned index, unsigned dst, unsigned lba)
{
    unsigned a=RING+16*index;
    poke(a,((SECTORS-1)<<4)|5);
    poke(a+4,dst-0x10000000);
    poke(a+8,BACKING);
    poke(a+12,lba);
}
static void publish(trial *t, unsigned n)
{
    t->publish=stamp();
    poke(TAIL,n);
    t->posted=stamp();
}
static bool head_done(trial *t,unsigned n)
{
    t->observe=stamp();
    for (;;) {
        unsigned v=peek(LIST), tick=stamp(), h=(v>>16)&63;
        if (!t->reads++) { t->first_head=v; t->first=tick; }
        if (!(v&ON) || (v&0x70000000u) || (v&63)!=n || (h!=n && h!=n-1) ||
            tick-t->posted>TICKS_FROM_MS(1000)) return false;
        if (h==n) {
            t->head=tick;
            t->final_head=v;
            return !(v&BUSY);
        }
    }
}
static bool project_band(trial *t, unsigned cart, uint8_t *data, float *out)
{
    if (!payload(t,data,cart,VALID)) return false;
    t->before=stamp();
    bool ok=tb_pk_project(&sp,&prepared,data,VALID,64,out);
    t->project=stamp();
    return ok;
}
static bool prefill_pair(void)
{
    if (!stage_sd(UP_LBA,CART,56) || !stage_sd(BAND_LBA,B,56) ||
        !audit_read(&witness,CART) || !audit_read(&staged_reference,B)) return false;
    for (unsigned i=0;i<56;++i)
        if (!memcmp(witness.bytes+512*i,staged_reference.bytes+512*i,512)) return false;
    return cart_bounds(false);
}
static bool pair_checked(void)
{
    if (memcmp(stage.payload,staged_reference.bytes,VALID) ||
        memcmp(second.payload,witness.bytes,VALID) ||
        memcmp(result.output,reference_bits,sizeof reference_bits) ||
        memcmp(second_result.output,up_bits,sizeof up_bits)) return false;
    for (unsigned i=0;i<16;i++)
        if (stage.lo[i]!=0xa5a5a5a5u || stage.hi[i]!=0xa5a5a5a5u ||
            second.lo[i]!=0xa5a5a5a5u || second.hi[i]!=0xa5a5a5a5u) return false;
    for (unsigned i=0;i<4;i++)
        if (result.low[i]!=0xa5a5a5a5u || result.high[i]!=0xa5a5a5a5u ||
            second_result.low[i]!=0xa5a5a5a5u || second_result.high[i]!=0xa5a5a5a5u) return false;
    return audit_read(&audit_image,CART) && !memcmp(audit_image.bytes,staged_reference.bytes,BACKING) &&
           audit_read(&audit_image,B) && !memcmp(audit_image.bytes,witness.bytes,BACKING) &&
           cart_bounds(false);
}
static unsigned run_trial(unsigned i)
{
    trial *g=logbook+i, *u=up_log+i;
    bool early=i==1 || i==2;
    if (!prefill_pair()) return 4;
    memset(&stage,0xa5,sizeof stage);
    memset(&second,0xa5,sizeof second);
    memset(&result,0xa5,sizeof result);
    memset(&second_result,0xa5,sizeof second_result);
    if (peek(LIST)&(ON|BUSY)) retain(134);
    g->start=stamp();
    data_cache_hit_writeback_invalidate(stage.payload,VALID);
    data_cache_hit_writeback_invalidate(second.payload,VALID);
    g->cache=stamp();
    g->mode=arm();
    g->arm=stamp();
    poke(LIST,0x5353);
    bool ok=peek(LIST)==ON;
    if (ok) {
        descriptor(0,CART,BAND_LBA);
        descriptor(1,B,UP_LBA);
        publish(g,1);
        ok=head_done(g,1);
        if (ok) {
            publish(u,2);
            if (!early) ok=head_done(u,2);
            if (ok) ok=project_band(g,CART,stage.payload,result.output);
            if (ok && early) ok=head_done(u,2);
            if (ok) ok=project_band(u,B,second.payload,second_result.output);
        }
    }
    if (!tb_pk_drain(&sp) || sp.failed || sp.loaded) retain(135);
    g->drain=stamp();
    stop_list(g);
    g->end_mode=peek(FAST);
    g->off=disarm();
    if (!ok || g->end_mode>>16!=0x5b06) return 5;
    if (!pair_checked()) return 6;
    g->checked=stamp();
    return 0;
}
static void band_log(unsigned i,unsigned n, trial *t)
{
    debugf(TAG ",SD,i=%u,n=%u,publish=%u,posted=%u,observe=%u,first=%u,head=%u,raw=0x%08x,final=0x%08x,reads=%u\n",
        i,n,t->publish,t->posted,t->observe,t->first,t->head,t->first_head,t->final_head,t->reads);
    debugf(TAG ",PI,i=%u,n=%u,enter=%u,issue=%u,post=%u,last=%u,idle=%u,join=%u,boot=%u,before=%u,project=%u,raw=%u,final=%u,polls=%u,tuple=0x%08x\n",
        i,n,t->enter,t->issue,t->post,t->last,t->idle,t->join,t->boot,t->before,t->project,t->raw,t->final,t->polls,t->tuple);
}
static void report(unsigned i)
{
    trial *g=logbook+i;
    debugf(TAG ",RUN,i=%u,start=%u,cache=%u,arm=%u,drain=%u,stop=%u,settled=%u,checked=%u,on=0x%08x,end=0x%08x,off=0x%08x\n",
        i,g->start,g->cache,g->arm,g->drain,g->stop,g->settled,g->checked,g->mode,g->end_mode,g->off);
    band_log(i,1,g);
    band_log(i,2,up_log+i);
}
