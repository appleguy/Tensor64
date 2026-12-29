/* The SC64 controller owns absolute sequence, descriptor freshness, guards
 * and the transport lease. The reader owns the current routed batch and
 * retains the RDRAM landing separately through the final consumer. */
static struct jvr_count {
    unsigned sessions, posted, ready, pi, use, release, bytes, ahead, wraps, pi_pending;
    uint64_t setup, publish, wait, close, settle;
} jvr_count[5];

static void jvr_close(void)
{
    if (!v8c_roll.owner) return;
    if (jv.kind || !MR_SP_JOINED || v8c_hp_pending() || v8c_ahead_pending() || v8c_roll_pending())
        v8c_retain(&controller,232);
    tbmt_read_begin();
    v8c_roll_finish(&controller);
    tbmt_read_end();
    --clocks[phase_index][owner].reads;
    struct jvr_count *count=&jvr_count[rh.phase];
    count->setup+=v8c_roll.setup;
    count->publish+=v8c_roll.publish;
    count->wait+=v8c_roll.wait;
    count->close+=v8c_roll.close;
    count->settle+=v8c_roll.settle;
    count->wraps+=v8c_roll.posted ? (v8c_roll.posted-1)/64 : 0;
}

static void jvr_begin(const struct v8x_batch *batch)
{
    if (!mr_wave.active || batch->expert>=MRD_EXPERTS ||
        mr_wave.next>=mr_wave.limit || mr_wave.next%MRD_PACKETS ||
        mr_wave.batch[mr_wave.next/MRD_PACKETS]!=batch->expert ||
        mr_wave.slot_by_expert[batch->expert]<mr_wave.count ||
        !MR_SP_JOINED || v8c_hp_pending() || v8c_ahead_pending() || v8c_roll_pending())
        v8c_retain(&controller,232);
    unsigned sectors=down_sectors(mr_wave.layer);
    if (sectors==37)
        jv_begin(JV_RING,jg_roll_q4,JV_LEN(jg_roll_q4),MRD_PACKETS,1);
    else if (sectors==53)
        jv_begin(JV_RING,jg_roll_half,JV_LEN(jg_roll_half),MRD_PACKETS,1);
    else
        v8c_retain(&controller,232);
    if (!jg_enable_rolling_sd(&jv.cursor,JVR_CREDIT))
        v8c_retain(&controller,232);
    jv.layer=mr_wave.layer;
    jv.expert=batch->expert;
    jv.batch=batch;
    if (!v8c_roll.owner) {
        tbmt_read_begin();
        v8c_roll_begin(&controller);
        tbmt_read_end();
        --clocks[phase_index][owner].reads;
        ++jvr_count[rh.phase].sessions;
    }
}

static int jvr_step(const struct jg_action *a)
{
    struct jvr_count *count=&jvr_count[rh.phase];
    struct mrd_transfer packet;
    if (!v8c_roll.owner || !mr_wave.active || jv.layer!=mr_wave.layer ||
        mr_wave.slot_by_expert[jv.expert]<mr_wave.count ||
        !mrd_lookup(jv.layer,jv.expert,a->request,&packet) ||
        a->ram || !MR_SP_JOINED)
        return JG_BAD;

    unsigned key=rh.phase<<24 | jv.layer<<16 | jv.expert<<8 | a->request;
    unsigned lba=packet.lba, sectors=packet.sectors;
    void *ram=jv_ram(a->ram);
    if (a->opcode==JG_USE || a->opcode==JG_RELEASE) {
        if (a->request!=jv.wanted || a->ram!=jv.slot || jv.payload!=ram)
            return JG_BAD;
        if (a->opcode==JG_USE) ++count->use;
        else ++count->release;
        return JG_DONE;
    }

    tbmt_read_begin();
    switch (a->opcode) {
    case JG_SD_ISSUE:
        v8c_roll_submit(&controller,key,lba,sectors,a->cart);
        ++count->posted;
        if (a->request>jv.wanted) ++count->ahead;
        break;
    case JG_SD_READY:
        v8c_roll_ready(&controller,key,lba,sectors,a->cart);
        ++count->ready;
        break;
    case JG_PI_ISSUE: {
        unsigned source;
        bool hit;
        if (a->request!=jv.wanted ||
            mr_address(&controller,lba,sectors,ram,&source,&hit)!=3 || hit)
            return JG_BAD;
        v8c_roll_start(&controller,key,lba,sectors,a->cart,ram);
        if (v8c_roll.head<v8c_roll.posted) ++count->pi_pending;
        break;
    }
    case JG_PI_JOIN_RESTORE:
        if (a->request!=jv.wanted) return JG_BAD;
        v8c_roll_join(&controller,key,lba,sectors,a->cart,ram);
        if (v8c_tuple()!=V8C_BOOT) return JG_BAD;
        mr_join(3,false,packet.padded);
        packet_ready(&controller,ram,packet.padded);
        jv.payload=ram;
        jv.slot=a->ram;
        ++count->pi;
        count->bytes+=packet.padded;
        if (owner==5) ++current.reads;
        break;
    default:
        return JG_BAD;
    }
    tbmt_read_end();
    if (a->opcode!=JG_PI_JOIN_RESTORE) --clocks[phase_index][owner].reads;
    return JG_DONE;
}

static void jvr_report(unsigned phases)
{
    for (unsigned i=1;i<=phases;i++) {
        const struct jvr_count *r=&jvr_count[i];
        debugf(TAG ",RING,i=%u,sessions=%u,posted=%u,ready=%u,pi=%u,use=%u,release=%u,bytes=%u,ahead=%u,wraps=%u,pi_pending=%u,setup=%llu,publish=%llu,wait=%llu,close=%llu,settle=%llu\n",
               i,r->sessions,r->posted,r->ready,r->pi,r->use,r->release,r->bytes,r->ahead,r->wraps,r->pi_pending,
               (unsigned long long)r->setup,(unsigned long long)r->publish,
               (unsigned long long)r->wait,(unsigned long long)r->close,
               (unsigned long long)r->settle);
    }
}

/* Author · packed-lowering · Codex GPT-6 · 01a2c091-1523-7861-bdc8-8104ecd2c174 · trial-r79.1 */
