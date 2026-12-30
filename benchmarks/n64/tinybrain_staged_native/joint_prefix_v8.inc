/* Only SD issues may run ahead of the gate. Its JG cursor and both RAM
 * grants remain separate until the gate's last consumer releases. */
static struct {
    struct jg_cursor cursor;
    struct jg_cart cart[JVR_CREDIT];
    struct jg_ram ram[JVR_PI_RAMS];
    unsigned first, expert, layer, phase;
    bool pending;
} suffix;

static int suffix_preissue(void *ctx,const struct jg_action *a)
{
    (void)ctx;
    if (a->opcode!=JG_SD_ISSUE) return JG_PAUSE;
    struct jvr_count *r=&jvr_count[rh.phase];
    uint64_t before=v8c_roll.publish;
    v8c_cont_submit(&controller,suffix.first+a->request,a->cart);
    r->publish+=v8c_roll.publish-before;
    ++r->posted;
    ++r->ahead;
    return JG_DONE;
}

static void suffix_post(unsigned expert)
{
    unsigned first=mr_wave.next;
    if (suffix.pending || first>=mr_wave.limit || first%MR_BANDS ||
        mr_wave.batch[first/MR_BANDS]!=expert || !jvx_ready(expert))
        v8c_retain(&controller,285);
    jvs_boundary();
    suffix=(__typeof__(suffix)){.first=first+MRD_GATE_PACKETS,.expert=expert,
        .layer=mr_wave.layer,.phase=rh.phase,.pending=true};
    mr_wave.started=true;
    jg_init(&suffix.cursor,MRD_DOWN_PACKETS,suffix.cart,JVR_CREDIT,suffix.ram,JVR_PI_RAMS);
    tbmt_read_begin();
    if (!jg_enable_rolling_sd(&suffix.cursor,JVR_CREDIT) ||
        jg_run(&suffix.cursor,suffix_rows[mr_wave.layer],SUFFIX_ACTIONS,suffix_preissue,NULL)!=JG_PAUSE ||
        suffix.cursor.posted_sd!=JVR_CREDIT)
        v8c_retain(&controller,285);
    tbmt_read_end();
    --clocks[phase_index][owner].reads;
}

static void suffix_begin(unsigned expert)
{
    unsigned first=mr_wave.next;
    if (first>=mr_wave.limit || first%MR_BANDS!=MRD_GATE_PACKETS ||
        mr_wave.batch[first/MR_BANDS]!=expert || js.chunk || v8c_roll_pending() ||
        v8c_roll_split_owned() || suffix.pending!=jvx_ready(expert))
        v8c_retain(&controller,285);
    if (!suffix.pending) jvs_boundary();
    jv_begin(JV_RING,suffix_rows[mr_wave.layer],SUFFIX_ACTIONS,MRD_DOWN_PACKETS,JVR_PI_RAMS);
    jv.layer=mr_wave.layer;
    jv.expert=expert;
    if (suffix.pending) {
        if (suffix.first!=first || suffix.expert!=expert ||
            suffix.phase!=rh.phase || suffix.layer!=mr_wave.layer)
            v8c_retain(&controller,285);
        /* Transfer the cursor. Its cart and RAM state still live in suffix. */
        jv.cursor=suffix.cursor;
        suffix.pending=false;
    } else {
        suffix.first=first;
        if (!jg_enable_rolling_sd(&jv.cursor,JVR_CREDIT)) v8c_retain(&controller,285);
    }
}

static int suffix_step(const struct jg_action *a)
{
    struct jvr_count *r=&jvr_count[rh.phase];
    unsigned ordinal=suffix.first+a->request;
    struct mrd_transfer p;
    if (ordinal>=mr_wave.limit || jv.layer!=mr_wave.layer ||
        mr_wave.batch[ordinal/MR_BANDS]!=jv.expert || !MR_SP_JOINED ||
        !mrd_lookup(jv.layer,jv.expert,ordinal%MR_BANDS,&p) || p.role!=MRD_DOWN ||
        owner!=7 || a->ram>=JVR_PI_RAMS) return JG_BAD;
    void *ram=jv_ram(a->ram);
    if (a->opcode==JG_USE || a->opcode==JG_RELEASE) {
        if (a->request!=jv.wanted || a->ram!=jv.slot || jv.payload!=ram) return JG_BAD;
        if (jv.pull) {
            if (a->opcode!=JG_USE) return JG_BAD;
            r->busy_use+=v8c_roll_pending() && (*PI_STATUS&1u);
            return JG_PAUSE;
        }
        if (a->opcode==JG_USE) ++r->use;
        else {
            r->busy_release+=v8c_roll_pending() && (*PI_STATUS&1u);
            v8c_cont_release(&controller,ordinal,ram);
            ++r->release;
        }
        return JG_DONE;
    }
    if (!jv.pull) return JG_PAUSE;
    tbmt_read_begin();
    switch (a->opcode) {
    case JG_SD_ISSUE: {
        uint64_t before=v8c_roll.publish;
        v8c_cont_submit(&controller,ordinal,a->cart);
        r->publish+=v8c_roll.publish-before;
        ++r->posted;
        r->ahead+=a->request>jv.wanted;
        break;
    }
    case JG_SD_READY: {
        uint64_t before=v8c_roll.wait;
        v8c_cont_ready(&controller,ordinal,a->cart);
        r->wait+=v8c_roll.wait-before;
        if (a->request!=jv.wanted) r->ready_before_use+=v8c_roll.wait-before;
        ++r->ready;
        break;
    }
    case JG_PI_ISSUE: {
        bool early=a->request!=jv.wanted;
        if (early && (a->request!=jv.wanted+1 || !jv.payload || ram==jv.payload)) return JG_BAD;
        v8c_cont_start(&controller,ordinal,a->cart,ram);
        ++r->slot[a->ram];
        r->early_pi+=early;
        r->pi_pending+=v8c_roll.head<v8c_roll.posted;
        break;
    }
    case JG_PI_JOIN_RESTORE: {
        if (a->request!=jv.wanted) return JG_BAD;
        uint64_t span=v8c_roll.span, wait=v8c_roll.pi_wait;
        uint32_t busy=v8c_roll.busy;
        v8c_cont_join(&controller,ordinal,a->cart,ram);
        r->span+=v8c_roll.span-span;
        r->pi_wait+=v8c_roll.pi_wait-wait;
        r->busy_join+=v8c_roll.busy-busy;
        mr_join(3,false,p.padded);
        packet_ready(&controller,ram,p.padded);
        jv.payload=ram;
        jv.slot=a->ram;
        ++r->pi;
        r->bytes+=p.padded;
        break;
    }
    default: return JG_BAD;
    }
    tbmt_read_end();
    if (a->opcode!=JG_PI_JOIN_RESTORE) --clocks[phase_index][owner].reads;
    return JG_DONE;
}

/* Author · tensor64-console · GPT-6 · 01a2befd-fafc-78b0-838a-f6a960f02b7d · trial-r79.1 */
