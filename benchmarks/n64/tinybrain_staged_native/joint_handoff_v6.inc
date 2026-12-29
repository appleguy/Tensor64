/* The successor owns its own cursor from issue through final handback. */
static const struct jvh_edge {
    uint16_t layer, last;
    uint8_t prior, successor, first, landing;
    unsigned source;
} jvh_edges[JV_LEN(jvt_attention)][2] __attribute__((used))={
/* RECORDS */
};
static struct {
    const struct jvh_edge *edge;
    unsigned phase;
    bool closed;
    struct jg_cursor cursor;
    struct jg_cart cart;
    struct jg_ram ram[2];
} jvh;

static bool jvh_ticket(void)
{
    const struct jvh_edge *e=jvh.edge;
    return e && jvh.phase==rh.phase && owner==3 && MR_SP_JOINED &&
        v8c_hp_pending() && v8c_hp.owner==&controller && v8c_hp.source==e->source &&
        v8c_hp.ram==jv_ram(e->landing) && jvh.cursor.pi && jvh.cursor.next==1 &&
        !v8c_ahead_pending() && !jvh.cursor.failure && v8c_tuple()==V8C_PWD0;
}

static bool jvh_retiring(void)
{
    if (!jvh.edge) return !v8c_hp_pending();
    return !jvh.closed && jvh_ticket() && jvh.edge->layer==jv.layer &&
        jvh.edge->prior==jva_role && jv.wanted==jvh.edge->last &&
        jv.cursor.next==jv.count && jv.cursor.used==jv.cursor.requests;
}

static int jvh_issue(void *ctx,const struct jg_action *a)
{
    (void)ctx;
    const struct jvh_edge *e=jvh.edge;
    if (a->opcode==JG_PI_JOIN_RESTORE) return JG_PAUSE;
    unsigned lba,sectors,source;
    bool hot;
    if (a->opcode!=JG_PI_ISSUE || a->request!=e->first || a->ram!=e->landing ||
        !jva_manifest(e->layer,e->successor,e->first,&lba,&sectors))
        return JG_BAD;
    lba+=V8C_PACKED_FIRST;
    if (rq_address(lba,sectors,&source,&hot)!=2 || !hot || source!=e->source ||
        !jvt_key(JV_ATTN,e->layer,e->successor,e->first,lba,sectors,source))
        return JG_BAD;
    tbmt_read_begin();
    if (v8c_hp_start(&controller,lba,sectors,source,jv_ram(a->ram))) return JG_FAULT;
    tbmt_read_end();
    --clocks[phase_index][owner].reads;
    ++jva_counts[rh.phase].traffic.pi;
    ++jva_counts[rh.phase].traffic.overlap;
    return JG_DONE;
}

static void jvh_launch(unsigned request)
{
    if (jva_role>=2) return;
    const struct jvh_edge *e=&jvh_edges[jv.layer][jva_role];
    /* Opaque address keeps the same reader and read-only table for a zero mask. */
    __asm__ volatile ("" : "+r"(e));
    if (!e->source) return;
    if (jvh.edge || rh.phase<2 || rh.phase>4 || owner!=3 || rq.filled!=RQ_BANDS ||
        !MR_SP_JOINED || jv.kind!=JV_ATTN || !jv.pull || request!=e->last ||
        jv.cursor.rams!=2 || jv.cursor.pi || v8c_hp_pending() || v8c_ahead_pending() ||
        jv.slot==e->landing || jv.payload!=jv_ram(jv.slot) ||
        jv.ram[e->landing].state!=JG_EMPTY || jv.ram[jv.slot].state!=JG_READY)
        v8c_retain(&controller,232);
    const struct jvt_visit *plan=&jvt_attention[e->layer][e->successor];
    if (plan->length<2 || plan->rows[0].opcode!=JG_PI_ISSUE ||
        plan->rows[1].opcode!=JG_PI_JOIN_RESTORE || plan->rows[1].request!=e->first ||
        plan->rows[1].ram!=e->landing)
        v8c_retain(&controller,232);
    jvh.edge=e;
    jvh.phase=rh.phase;
    jvh.closed=false;
    jvh.cart=(struct jg_cart){.catalog=true};
    jg_init(&jvh.cursor,plan->requests,&jvh.cart,1,jvh.ram,2);
    if (jg_run(&jvh.cursor,plan->rows,plan->length,jvh_issue,NULL)!=JG_PAUSE ||
        !jvh_ticket()) v8c_retain(&controller,232);
}

static void jvh_adopt(const struct jvt_visit *plan,unsigned layer,unsigned role,unsigned rams)
{
    /* No second submission. Resume the verified row at PI_JOIN_RESTORE. */
    if (jv.kind || jv.pull || jv.payload || !jvh.closed || !jvh_ticket() ||
        layer!=jvh.edge->layer || role!=jvh.edge->successor || rams!=2 ||
        jvh.cursor.stream!=plan->rows || jvh.cursor.length!=plan->length ||
        jvh.cursor.requests!=plan->requests)
        v8c_retain(&controller,232);
    jv.kind=JV_ATTN;
    jv.rows=plan->rows;
    jv.count=plan->length;
    jv.cart[0]=jvh.cart;
    jv.ram[0]=jvh.ram[0];
    jv.ram[1]=jvh.ram[1];
    jv.cursor=jvh.cursor;
    jv.cursor.cart=jv.cart;
    jv.cursor.ram=jv.ram;
    jvh.edge=NULL;
}

/* Author · Codex GPT-6 program_generalization · 01a2c377-692a-7e12-80d1-82a74a42227d · trial-r79.1 */
