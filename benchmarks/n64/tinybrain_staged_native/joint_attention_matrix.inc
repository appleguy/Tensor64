#define JVA_PAIR(role) {{jg_##role##_serial,JV_LEN(jg_##role##_serial)}, \
                         {jg_##role##_early,JV_LEN(jg_##role##_early)}}
static const struct {
    const struct jg_action *rows;
    size_t length;
} jva_actions[4][2]={
    JVA_PAIR(q), JVA_PAIR(k), JVA_PAIR(v), JVA_PAIR(o)
};
#undef JVA_PAIR

bool jva_open(unsigned layer,unsigned role,unsigned requests)
{
    if (rh.phase==1) return false;
    if (rh.phase<2 || rh.phase>4 || owner!=3 || rq.filled!=RQ_BANDS ||
        role>=JV_LEN(jva_actions) || layer>=RQ_BANDS/32 ||
        !requests || requests>RQ_BANDS-rq.visited || rq.visited>=RQ_BANDS)
        v8c_retain(&controller,232);
    uintptr_t one=(uintptr_t)tbmd_packet(), two=(uintptr_t)hp_second;
    if (((one|two)&63u) || !(one+65536u<=two || two+65536u<=one))
        v8c_retain(&controller,232);
    unsigned mode=jva_early;
    if (mode>1) v8c_retain(&controller,232);
    const __typeof__(**jva_actions) *plan=&jva_actions[role][mode];
    jv_begin(JV_ATTN,plan->rows,plan->length,requests,2);
    jv.layer=layer;
    jva_role=role;
    return true;
}

const void *jva_read(unsigned request) { return jv_read(NULL,request); }
void jva_release(void) { jv_release(NULL); }

void jva_close(void)
{
    if (jv.kind || v8c_hp_pending() || !MR_SP_JOINED) v8c_retain(&controller,232);
    ++jva_counts[rh.phase].matrices;
}

void jva_abort(void)
{
    if (jv.kind==JV_ATTN || (owner==3 && v8c_hp_pending()))
        v8c_retain(&controller,232);
}

static void jva_report(unsigned phases)
{
    for (unsigned i=1;i<=phases;i++) {
        const __typeof__(*jva_counts) *a=&jva_counts[i];
        const struct jv_counts *c=&a->traffic;
        debugf(TAG ",ATPI,i=%u,matrices=%u,pi=%u,overlap=%u,join=%u,use=%u,release=%u,slot0=%u,slot1=%u,bytes=%u,wait=%u,span=%u\n",
               i,a->matrices,c->pi,c->overlap,c->join,c->use,c->release,c->slot0,c->slot1,
               a->bytes,a->wait,a->span);
    }
}
