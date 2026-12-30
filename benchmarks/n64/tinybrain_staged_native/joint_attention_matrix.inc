#define JVA_PAIR(role) {{jg_##role##_serial,JV_LEN(jg_##role##_serial)}, \
                         {jg_##role##_early,JV_LEN(jg_##role##_early)}}
static const struct {
    const struct jg_action *rows;
    size_t length;
} jva_actions[4][2]={
    JVA_PAIR(q), JVA_PAIR(k), JVA_PAIR(v), JVA_PAIR(o)
};
#undef JVA_PAIR

#if JG_ACTIVE_DEMAND
static int rq_open(unsigned layer,unsigned role,unsigned requests);
#endif

bool jva_open(unsigned layer,unsigned role,unsigned requests)
{
#if JG_ACTIVE_DEMAND
    if (rh.phase==1) {
        int hot=rq_open(layer,role,requests);
        if (hot<0 || owner!=3 || jv.kind || v8c_hp_pending() || !MR_SP_JOINED)
            v8c_retain(&controller,232);
        if (!hot) return false;
    } else {
#endif
    if (rh.phase==1) return false;
    if (rh.phase<2 || rh.phase>4 || owner!=3 || rq.filled!=RQ_BANDS ||
        role>=JV_LEN(jva_actions) || layer>=RQ_BANDS/32 ||
        !requests || requests>RQ_BANDS-rq.visited || rq.visited>=RQ_BANDS)
        v8c_retain(&controller,232);
#if JG_ACTIVE_DEMAND
    }
#endif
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

#if JG_ACTIVE_DEMAND
/* These are pointers into the checked token catalog. The layer's slot in
 * that catalog does not change when its last tile omits query and output. */
static int rq_open(unsigned layer,unsigned role,unsigned requests)
{
    if (layer>=JV_LEN(jvt_attention) || role>=JV_LEN(*jvt_attention) ||
        rq.visited-rq_tile.visit!=rq_tile.end-rq_tile.first) return -1;
    const struct jvt_visit *matrix=jvt_attention[layer];
    unsigned first=matrix[role].packets-jvt_attn_keys;
    if (!requests || requests!=matrix[role].requests || first>=RQ_BANDS ||
        requests>RQ_BANDS-first) return -1;
    bool final=layer+1==JV_LEN(jvt_attention);
    if (first!=rq_tile.next) {
        if (!final || role!=RQ_K || rq_tile.next!=(unsigned)(matrix[RQ_Q].packets-jvt_attn_keys))
            return -1;
        rq_tile.kv_only=true;
    }
    if (!first && rq_tile.end) {
        if (!rq_tile.kv_only || rq_tile.role!=RQ_V ||
            rq_tile.tile+1>=JG_ACTIVE_TILE_CAPACITY) return -1;
        rq_tile.kv_only=false;
        ++rq_tile.tile;
    }
    rq_tile.layer=layer;
    rq_tile.role=role;
    rq_tile.first=first;
    rq_tile.end=first+requests;
    rq_tile.visit=rq.visited;
    rq_tile.next=rq_tile.kv_only && role==RQ_V ? 0 : rq_tile.end;
    unsigned last=!final ? RQ_O : role==RQ_K ? RQ_V : role;
    rq_tile.run_end=(matrix[last].packets-jvt_attn_keys)+matrix[last].requests;
    if (rq_tile.run_end>RQ_BANDS || rq_tile.run_end<rq_tile.end) return -1;
    bool hot=rq_ready(first);
    if (rq_tile.tile && hot!=(!final || role==RQ_K || role==RQ_V)) return -1;
    for (unsigned i=first+1;i<rq_tile.end;i++) if (rq_ready(i)!=hot) return -1;
    return hot;
}
#endif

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
