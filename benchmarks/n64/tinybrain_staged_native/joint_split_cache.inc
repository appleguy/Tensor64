struct jcb_index {
    const struct jc_plan *const *plans;
    unsigned count;
};
#define JCB_INDEX(a) {a, sizeof(a)/sizeof((a)[0])}
/* JCB_TABLES */

static const struct jc_plan *jcb_plan;
static struct jc_cursor jcb_cursor;
/* scale_cache.inc defines this state later in the native translation unit. */
static unsigned sc_previous[2];

static const struct jc_plan *jcb_select(void)
{
    struct jcb_index index;
    switch (js.kind) {
    case 1: index=(struct jcb_index)JCB_INDEX(jcb_head); break;
    case 2: index=(struct jcb_index)JCB_INDEX(jcb_attention); break;
#ifdef JS_EXPERT
    case 4:
        if (js.layer>=sizeof(jcb_expert)/sizeof(jcb_expert[0])) return NULL;
        index=jcb_expert[js.layer];
        break;
#endif
    default: return NULL;
    }
    return js.chunk->first<index.count ? index.plans[js.chunk->first] : NULL;
}

static bool jcb_boundary(const struct v8c_roll_transfer *t, enum jc_phase phase)
{
    if (!jcb_plan || !js.chunk || !MR_SP_JOINED || t->ram!=js.landing ||
        js.cursor.next>=js.chunk->length)
        return false;
    const struct jg_action *a=js.chunk->actions+js.cursor.next;
    bool before=phase==JC_BEFORE_WRITE;
    if ((!before && phase!=JC_AFTER_WRITE) ||
        a->opcode!=(before ? JG_PI_ISSUE : JG_PI_JOIN_RESTORE) ||
        a->request!=js.wanted || a->ram!=0)
        return false;
    unsigned i=js.chunk->first+a->request;
    unsigned key=i+1+(js.kind==1 ? jc_attention.count : 0);
#ifdef JS_EXPERT
    if (js.kind==4) key=js.transfer[a->request].key;
#endif
    uint32_t address=(uintptr_t)t->ram;
    if (t->key!=key || address<0x80000000u || address>=0x80800000u ||
        !t->sectors || t->sectors>(0x80800000u-address)/512u)
        return false;
    unsigned bytes=t->sectors*512u;
#ifdef JCB_TEST_OPS
    const struct jc_ops *ops=&jcb_test_ops;
#else
    const struct jc_ops *ops=&jc_libdragon_ops;
#endif
    if (!jc_cache_step(&jcb_cursor,jcb_plan,a->request+1,phase,address,bytes,
                       address,address+bytes,ops,NULL))
        return false;
    /* Neither phase creates sparse prior-shape provenance. A subsequent
     * legacy preparation must establish it again for the primary landing. */
    sc_previous[0]=0;
    return true;
}

static void jcb_account(const struct v8c_roll_transfer *t, uint64_t post)
{
    dc_account(0,t->sectors*512u,(unsigned)(v8c_roll.cache_cost+post));
}
