/* Select the plan only for a complete, acknowledged resident hit in the
 * current routed batch. FPGA rechecks the ordinal and guarded cart source. */
static bool jvx_ready(unsigned expert)
{
#if JG_ACTIVE_DEMAND
    if (!rh.phase || (rh.phase==1 && !mr_tile)) return false;
#else
    if (rh.phase<=1) return false;
#endif
    if (!mr_wave.active || expert>=MR_EMPTY) return false;
    unsigned id=mr_wave.slot_by_expert[expert];
    return id<mr_wave.count && id<MR_MAX_QUOTA &&
           mr_wave.slot+id<MR_COUNT && mr_wave.prior[id]==expert &&
           mr_wave.next_id[id]==expert && mr_ready[mr_wave.slot+id]==expert;
}

unsigned v8x_planned_ram(const struct v8x_batch *batch,const struct v8x_op *op,
                         unsigned ordinal)
{
    if (!jvx_ready(batch->expert)) return op->ram;
    return ordinal<MRD_GATE_PACKETS ? jvx_gate_ram[ordinal] : 2u;
}

static void jvx_grants(const struct v8x_grant *grant,struct v8a_ram ram[2])
{
    uintptr_t first=(uintptr_t)tbmd_packet(), second=(uintptr_t)hp_second;
    if (!grant || !grant->ram || grant->rams!=1 ||
        grant->ram[0].addr!=tbmd_packet() || grant->ram[0].capacity<65536u ||
        ((first|second)&63u) ||
        !(first+65536u<=second || second+65536u<=first))
        v8c_retain(&controller,232);
    ram[0]=grant->ram[0];
    ram[1]=(struct v8a_ram){.addr=hp_second,.capacity=65536u};
}

static void jvx_begin(unsigned kind,const struct jg_action *rows,size_t count,
                      unsigned packets,unsigned layer,unsigned expert)
{
    jv_begin(kind,rows,count,packets,2);
    jv.layer=layer;
    jv.expert=expert;
}

static struct jvx_phase {
    struct jv_counts traffic;
    unsigned bytes, gate, down_q4, down_half;
} jvx_counts[5];

static void jvx_report(unsigned phases)
{
    for (unsigned i=1;i<=phases;i++) {
        const struct jvx_phase *x=&jvx_counts[i];
        const struct jv_counts *a=&x->traffic;
        debugf(TAG ",XPI,i=%u,pi=%u,overlap=%u,join=%u,use=%u,release=%u,slot0=%u,slot1=%u,bytes=%u,gate=%u,down_q4=%u,down_half=%u\n",
               i,a->pi,a->overlap,a->join,a->use,a->release,a->slot0,a->slot1,
               x->bytes,x->gate,x->down_q4,x->down_half);
    }
}

/* Author · packed-lowering · Codex GPT-6 · 01a2c091-1523-7861-bdc8-8104ecd2c174 · trial-r79.1 */
