/* Called around the existing down projection loop, after the ordinary read
 * and after the final synchronous project for this packet, respectively. */
void da_begin(unsigned layer, unsigned expert, unsigned row, unsigned bytes, const void *payload)
{
    if (da_landing || da_pending || v8c_ahead_pending() || !MR_SP_JOINED ||
        v8c_tuple()!=V8C_BOOT || payload!=tbmd_packet() || !mr_wave.active ||
        layer!=mr_wave.layer || expert>=MR_EMPTY || row%64u || row/64u>=DOWN_COUNT ||
        !mr_wave.next || mr_wave.next>mr_wave.limit)
        v8c_retain(&controller,180);
    unsigned index=mr_wave.next-1, ordinal=row/64u;
    if (index%MR_BANDS!=16u+ordinal || mr_wave.batch[index/MR_BANDS]!=expert)
        v8c_retain(&controller,180);
    unsigned sectors=down_sectors(layer);
    if (sectors!=mr_map[layer].down || (sectors!=37u && sectors!=53u) || bytes!=down_valid(layer))
        v8c_retain(&controller,180);

    struct da_counts *a=&da_counts[rh.phase];
    da_landing=true;
    if (!ordinal) ++a->cold;
    unsigned next=down_next(ordinal), slot=mr_wave.slot_by_expert[expert];
    if (next==DOWN_COUNT) {
        if (ordinal+1u!=DOWN_COUNT) v8c_retain(&controller,180);
        ++a->tail;
    } else if (next!=ordinal+1u || next>=DOWN_COUNT) {
        v8c_retain(&controller,180);
    } else if (slot<mr_wave.count) {
        if (mr_wave.prior[slot]==expert) ++a->hit;
        else ++a->fill;
    } else if (da_mode!=1u) {
        ++a->serial;
    } else {
        uint32_t lba=mr_map[layer].lba[2]+(expert*DOWN_COUNT+next)*sectors;
        uint32_t began=v8c_clock();
        if (v8c_ahead_submit(&controller,lba,sectors)) v8c_retain(&controller,180);
        a->issue+=v8c_clock()-began;
        da_pending=mr_wave.next;
        ++a->submit;
    }
    da_tick=v8c_clock();
}

void da_release(void)
{
    if (!da_landing || !MR_SP_JOINED) v8c_retain(&controller,180);
    struct da_counts *a=&da_counts[rh.phase];
    uint32_t observed=v8c_clock(), project=observed-da_tick;
    a->project+=project;
    ++a->release;
    if (da_pending) {
        a->window+=project;
        if (v8c_ahead_poll(&controller)) ++a->ready;
        else {
            ++a->busy;
            a->busy_window+=project;
        }
        a->sample+=v8c_clock()-observed;
    }
    da_landing=false;
}

static void da_report(unsigned phases)
{
    for (unsigned i=1;i<=phases;i++) {
        const struct da_counts *a=&da_counts[i];
        debugf(TAG ",DOWN,i=%u,cold=%u,hit=%u,fill=%u,tail=%u,serial=%u,submit=%u,claim=%u,release=%u,busy=%u,ready=%u,issue=%llu,project=%llu,sample=%llu,busy_window=%llu,wait=%llu,window=%llu\n",
               i,a->cold,a->hit,a->fill,a->tail,a->serial,a->submit,a->claim,a->release,a->busy,a->ready,
               (unsigned long long)a->issue,(unsigned long long)a->project,
               (unsigned long long)a->sample,(unsigned long long)a->busy_window,
               (unsigned long long)a->wait,(unsigned long long)a->window);
    }
}

/* Author · packed-lowering · Codex GPT-6 · 01a2c091-1523-7861-bdc8-8104ecd2c174 · trial-r79 */
