#ifndef T64_V8_IMAGE_C_HEAD_PI_H
#define T64_V8_IMAGE_C_HEAD_PI_H
/* Include after resident.inc. V8C_ATTENTION_PI also requires resident_attention.inc.
 * Only a completed, immutable fill may supply PI. No other cart access from
 * start to join, even on consumer failure. Join before publishing a packet.
 * The caller keeps each destination exclusive through final SP use. */
static struct {
    struct v8_image_c *owner;
    void *ram;
    uint32_t lba, sectors, source, issued;
    uint32_t span, wait;
    bool busy;
} v8c_hp;

static inline bool v8c_hp_pending(void)
{
    return v8c_hp.owner != 0;
}

static inline void v8c_hp_finish(struct v8_image_c *c)
{
    if (v8c_hp_pending())
        v8c_retain(v8c_hp.owner, c == v8c_hp.owner ? 220 : 221);
}

static inline bool v8c_hp_ready(uint32_t lba, uint32_t sectors, uint32_t source)
{
    unsigned expected;
    bool hot;
#if defined(V8C_ATTENTION_PI) && V8C_ATTENTION_PI
    /* rq.visited still names this band until the caller publishes the join.
     * Never fall through to a head lookup on a failed attention lookup. */
    if (owner==3)
        return rq_address(lba,sectors,&expected,&hot)==2 && hot && expected==source;
    if (owner!=9) return false;
#endif
    return rh_address(lba,sectors,&expected,&hot)==1 && hot && expected==source;
}

static inline int v8c_hp_start(struct v8_image_c *c, uint32_t lba, uint32_t sectors,
                               uint32_t source, void *ram)
{
    v8c_hp_finish(c);
    if (!c || !c->active || !c->acquired || c->failure || c->quiesced) return -1;
#ifdef T64_V8_IMAGE_C_AHEAD_H
    v8c_ahead_finish(c);
#endif
    if (!v8c_admitted(lba,sectors) || !v8c_landing(ram,sectors*512u) ||
        !v8c_hp_ready(lba,sectors,source))
        return v8c_fail(c,222);
    if (c->calls!=c->armed || c->calls!=c->restored || v8c_tuple()!=V8C_BOOT ||
        sc64aux_pi_reset_count()!=c->epoch)
        v8c_retain(c,223);

    v8c_hp.owner=c;
    v8c_hp.ram=ram;
    v8c_hp.lba=lba;
    v8c_hp.sectors=sectors;
    v8c_hp.source=source;
    uint32_t t=v8c_clock();
    data_cache_hit_writeback_invalidate(ram,sectors*512u);
    uint32_t clean=v8c_clock();
    v8c_poke(c,V8C_MODE,0x53430006u);
    c->last_mode=v8c_peek(c,V8C_MODE);
    if ((c->last_mode>>16)!=0x5b06) v8c_retain(c,224);
    ++c->armed;
    v8c_tune(V8C_PWD0);
    if (v8c_tuple()!=V8C_PWD0) v8c_retain(c,225);
    v8c_idle(c);
    uint32_t issued=v8c_clock();
    dma_read_raw_async(ram,source,sectors*512u);
    c->first_pi=*PI_STATUS;
    if ((c->first_pi&5u)!=1u) v8c_retain(c,226);
    v8c_hp.issued=issued;
    c->cache_ticks+=clean-t;
    c->arm_ticks+=issued-clean;
    c->pi_ticks+=v8c_clock()-issued;
    return 0;
}

static inline int v8c_hp_join(struct v8_image_c *c, uint32_t lba, uint32_t sectors,
                              uint32_t source, void *ram)
{
    uint32_t start=v8c_clock();
    if (!v8c_hp_pending() || v8c_hp.owner!=c || v8c_hp.ram!=ram ||
        v8c_hp.lba!=lba || v8c_hp.sectors!=sectors || v8c_hp.source!=source)
        v8c_retain(v8c_hp_pending() ? v8c_hp.owner : c,227);
#if defined(V8C_ATTENTION_PI) && V8C_ATTENTION_PI
    /* The two resident spans are disjoint. Recheck the attention owner
     * and cursor using only local state while PI may still be busy. */
    if (source>=RQ_CART && source<RQ_END && !v8c_hp_ready(lba,sectors,source))
        v8c_retain(c,227);
#endif
    uint32_t status=*PI_STATUS;
    if ((status&4u) || v8c_tuple()!=V8C_PWD0) v8c_retain(c,228);
    v8c_hp.busy=(status&1u)!=0;
    v8c_idle(c);
    uint32_t idle=v8c_clock();
    *PI_STATUS=2;
    MEMORY_BARRIER();
    v8c_idle(c);
    uint32_t joined=v8c_clock();
    v8c_tune(V8C_BOOT);
    if (v8c_tuple()!=V8C_BOOT) v8c_retain(c,229);
    c->last_mode=v8c_peek(c,V8C_MODE);
    v8c_poke(c,V8C_MODE,0x53430000u);
    if ((v8c_peek(c,V8C_MODE)>>16)!=0x5b00 || (c->last_mode>>16)!=0x5b06 ||
        sc64aux_pi_reset_count()!=c->epoch)
        v8c_retain(c,230);

    /* Observed span includes the entire intervening project. Only the
     * two non-overlapping reader intervals contribute to the PI rail. */
    v8c_hp.span=idle-v8c_hp.issued;
    v8c_hp.wait=idle-start;
    c->pi_ticks+=v8c_hp.wait;
    c->join_ticks+=joined-idle;
    c->restore_ticks+=v8c_clock()-joined;
    ++c->restored;
    ++c->calls;
    c->sectors+=sectors;
    v8c_hp.owner=0;
    return 0;
}
#endif
/* Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79 */
