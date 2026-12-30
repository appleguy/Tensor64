/* One b18 attention-preparation action per layer and role. The checked split
 * stream, not this observer, issues, acknowledges and retires all transfers. */
static const volatile struct {
    uint16_t enabled, rsp[4][3], early[3];
} jpa_plan = JPA_PLAN;
extern volatile unsigned jpa_loads;
static struct jpa_stats {
    unsigned n[3], ticks[3], seen[3], loads, repaired, peak, joined, site, within;
} jpa[4];

static inline unsigned jpa_now(void)
{
    unsigned n;
    __asm__ volatile(".set push\n.set noreorder\nmfc0 %0,$9\nnop\nnop\nnop\nnop\n.set pop"
                     : "=r"(n) :: "memory");
    return n;
}

/* After js_release the old landing is free. An early T4 post is still
 * outstanding even when the physical engine has already finished. */
static bool jpa_boundary(unsigned layer, unsigned cut, bool early)
{
    if (owner!=3 || jv.kind || jc.packet || v8c_hp_pending() || v8c_ahead_pending() ||
        v8c_roll_pending() || v8c_roll.serial_sectors || v8c_roll.held.key || v8c_roll.ready ||
        v8c_roll.posted-v8c_roll.joined!=(unsigned)early ||
        v8c_roll_split_owned()!=early)
        return false;
    if (!cut) return !js.chunk;
    unsigned index=32*layer+cut;
    if (!js.chunk || !js.consumed || js.kind!=2 || js.stream!=&jc_attention ||
        js.chunk->first!=32*layer || js.chunk->count!=32 || js.wanted+1!=cut ||
        index>=jc_attention.count || js.cursor.used!=cut || js.cursor.pi ||
        js.cursor.sd!=early || js.cursor.failure || js.ram.state!=JG_EMPTY ||
        js.cursor.stream!=js.chunk->actions || js.cursor.next>=js.chunk->length)
        return false;
    const struct jg_action *next=js.chunk->actions+js.cursor.next;
    if (next->request!=cut || next->cart!=cut || next->ram ||
        next->opcode!=(early ? JG_SD_READY : JG_SD_ISSUE)) return false;
    if (!early) return js.carts[cut].state==JG_EMPTY;
    const struct jc_packet *p=jc_attention.packets+index;
    const struct v8c_roll_transfer *t=&v8c_roll.next;
    return js.carts[cut].state==JG_BUSY && js.carts[cut].request==cut &&
           t->key==index+1 && t->lba==p->lba && t->sectors*512u==p->bytes &&
           t->source==p->source && t->ram==js.landing;
}

bool jpa_prepare(struct tb_pk_sp *sp, struct tb_pk_input *dst, enum tb_pk_format f,
                 const float *x, unsigned layer, unsigned role)
{
    const unsigned start=jpa_now(), phase=rh.phase;
    const unsigned op=role==1 ? 0 : role==3 ? 1 : 2;
    if (phase<1 || phase>4 || layer>=12 || (role!=1 && role!=3 && role!=4) ||
        f!=(op==1 ? TB_PK_Q8_A12 : TB_PK_Q4) || !sp || sp->failed || sp->loaded ||
        !MR_SP_JOINED || !dst || !x || (((uintptr_t)x|(uintptr_t)dst)&15u))
        v8c_retain(&controller,234);
    struct jpa_stats *b=jpa+phase-1;
    const unsigned bit=1u<<layer;
    const bool rsp=(jpa_plan.rsp[phase-1][op]&bit)!=0;
    const bool early=phase==1 && (jpa_plan.early[op]&bit);
    const unsigned cut=(phase==1 && op) ? (op==1 ? 16 : 20) : 0;
    const unsigned calls=phase==1 && !(layer==11 && op==2) ? 23 : 1;
    if (b->site!=3*layer+op || (rsp && (early || !jpa_plan.enabled)) ||
        !jpa_boundary(layer,cut,early)) v8c_retain(&controller,234);

    const unsigned before=jpa_loads;
    unsigned repaired=0;
    if (rsp) {
        enum tb_pk_ap_result rc=tb_pk_prepare_rsp(sp,dst,f,x,768);
        if (rc!=TB_PK_AP_RSP) {
            if (rc==TB_PK_AP_ERROR) (void)tb_pk_drain(sp);
            v8c_retain(&controller,234);
        }
        repaired=tb_pk_ap_repairs;
    } else if (!tb_pk_prepare(dst,f,x,768)) v8c_retain(&controller,234);

    const unsigned loads=jpa_loads-before;
    if (loads!=(unsigned)rsp || !MR_SP_JOINED || sp->failed || sp->loaded ||
        dst->format!=f || dst->cols!=768 || repaired>(op==1 ? 96u : 0u) ||
        !jpa_boundary(layer,cut,early)) v8c_retain(&controller,234);
    b->loads+=loads;
    b->repaired+=repaired;
    if (repaired>b->peak) b->peak=repaired;
    ++b->n[op];
    ++b->joined;
    if (++b->within==calls) {
        if (rsp) b->seen[op]|=bit;
        b->within=0;
        ++b->site;
    }
    b->ticks[op]+=jpa_now()-start;
    return true;
}

static void jpa_report(unsigned end)
{
    for (unsigned p=1;p<end;++p) {
        const struct jpa_stats *b=jpa+p-1;
        debugf(TAG ",AP,i=%u,mode=%u,q=%u,v=%u,o=%u,tq=%u,tv=%u,to=%u,loads=%u,rep=%u,max=%u,joined=%u,mq=%u,mv=%u,mo=%u\n",
            p,(unsigned)jpa_plan.enabled,b->n[0],b->n[1],b->n[2],
            b->ticks[0],b->ticks[1],b->ticks[2],b->loads,b->repaired,b->peak,b->joined,
            b->seen[0],b->seen[1],b->seen[2]);
    }
}
/* Author · rate-frontier · Codex GPT-6 · 01a2b940-8c88-7dd0-9cb7-57f139d15df0 · trial-r79.1 */
