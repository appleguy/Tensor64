#define MR_SP_JOINED ((*SP_STATUS&(SP_STATUS_DMA_BUSY|SP_STATUS_DMA_FULL|SP_STATUS_HALTED))==SP_STATUS_HALTED)

static bool mr_bind(const struct v8x_plan *p)
{
    if (!rh.phase || rh.phase>4 || mr_wave.active || !p || !p->batches ||
        p->layer>=12 || p->layer!=mr_layers || p->count<4 || p->count>24 ||
        !p->positions || p->positions>V8X_TILE) return false;
    unsigned fan[24]={0}, used=0, selected=0;
    unsigned layer=p->layer, slot, count;
#ifdef MRP_LAYERS_BOUND
    if (!mrp_slice(layer,&slot,&count)) return false;
#else
    slot=mr_start[layer];
    count=mr_start[layer+1]-slot;
#endif
    mr_wave=(__typeof__(mr_wave)){.layer=layer,.slot=slot,.count=count,.limit=p->count*MR_BANDS};
    for (unsigned j=0;j<p->count;j++) {
        const struct v8x_batch *b=p->batches+j;
        unsigned e=b->expert;
        if (e>=24 || fan[e] || !b->count || b->count>p->positions || !b->down_id)
            return false;
        mr_wave.batch[j]=e;
        used|=1u<<e;
        fan[e]=b->count;
    }
    for (unsigned e=0;e<24;e++) mr_wave.slot_by_expert[e]=MR_EMPTY;
    for (unsigned i=0;i<MR_MAX_QUOTA;i++)
        mr_wave.prior[i]=mr_wave.next_id[i]=i<count ? mr_ready[slot+i] : MR_EMPTY;
    mr_choose(fan,mr_wave.prior,mr_wave.next_id,count);
    for (unsigned i=0;i<count;i++) {
        unsigned old=mr_wave.prior[i], e=mr_wave.next_id[i];
        if (e>MR_EMPTY || (old<MR_EMPTY && (used&(1u<<old)) && e!=old) ||
            (e!=old && (e==MR_EMPTY || !(used&(1u<<e))))) return false;
        if (e==MR_EMPTY) continue;
        if (selected&(1u<<e)) return false;
        selected|=1u<<e;
        mr_wave.slot_by_expert[e]=i;
    }
    struct mr_record *record=&mr_records[rh.phase-1][layer];
    for (unsigned e=0;e<24;e++) record->fan[e]=fan[e];
    for (unsigned i=0;i<MR_MAX_QUOTA;i++) {
        record->prior[i]=mr_wave.prior[i];
        record->next[i]=mr_wave.next_id[i];
    }
    mr_wave.active=true;
    return true;
}

void mr_finish_wave(void)
{
    if (!mr_wave.active || mr_wave.next!=mr_wave.limit || controller.failure || !MR_SP_JOINED)
        v8c_retain(&controller,178);
    for (unsigned i=0;i<mr_wave.count;i++) {
        unsigned e=mr_wave.next_id[i];
        bool needed=e<MR_EMPTY && mr_records[rh.phase-1][mr_wave.layer].fan[e];
        if (mr_wave.joined[i]!=(needed ? MR_COMPLETE : 0)) v8c_retain(&controller,178);
        mr_guard(&controller,mr_wave.slot+i,true);
    }
    for (unsigned i=0;i<mr_wave.count;i++)
        mr_ready[mr_wave.slot+i]=mr_wave.next_id[i];
    mr_wave.active=false;
    ++mr_layers;
}

static void mr_report(unsigned phases)
{
    static const char digits[]="0123456789abcdefghijklmnopqrstuvw";
    for (unsigned i=0;i<phases;i++) {
        for (unsigned l=0;l<12;l++) {
            const struct mr_record *r=&mr_records[i][l];
            char prior[5], next[5], fan[25];
            for (unsigned j=0;j<MR_MAX_QUOTA;j++) {
                prior[j]=digits[r->prior[j]];
                next[j]=digits[r->next[j]];
            }
            prior[4]=next[4]=fan[24]='\0';
            for (unsigned e=0;e<24;e++) fan[e]=digits[r->fan[e]];
            debugf("TBLS,WAVE,i=%u,l=%u,q=%u,prior=%s,next=%s,fan=%s\n",
                   i+1,l,(unsigned)(mr_start[l+1]-mr_start[l]),prior,next,fan);
        }
    }
}

/* Author · packed-lowering · Codex GPT-6 · 01a2c091-1523-7861-bdc8-8104ecd2c174 · trial-r79 */
