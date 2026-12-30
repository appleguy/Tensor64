#define MR_SP_JOINED ((*SP_STATUS&(SP_STATUS_DMA_BUSY|SP_STATUS_DMA_FULL|SP_STATUS_HALTED))==SP_STATUS_HALTED)

#if JG_ACTIVE_DEMAND
/* The first tile ends after K/V in the final layer, so it has one fewer
 * expert wave. Keep those fanouts separate from the predicting tail. */
static struct mr_record mr_initial[JG_ACTIVE_TILE_CAPACITY-1][MRP_LAYERS-1];
static unsigned mr_tile;
#endif

static bool mr_bind(const struct v8x_plan *p)
{
    if (!rh.phase || rh.phase>4 || mr_wave.active || !p || !p->batches ||
#ifdef MRP_LAYERS_BOUND
        p->layer>=MRP_LAYERS ||
#else
        p->layer>=sizeof mr_records[0]/sizeof mr_records[0][0] ||
#endif
        p->count<V8X_RANKS || p->count>MR_EMPTY ||
        !p->positions || p->positions>V8X_TILE) return false;
#if JG_ACTIVE_DEMAND
    bool advance=rh.phase==1 && rq_tile.tile!=mr_tile;
    if (rh.phase==1 && (rq_tile.role!=RQ_O || rq_tile.layer!=p->layer ||
        rq.visited-rq_tile.visit!=rq_tile.end-rq_tile.first ||
        !rq_ready(rq_tile.end-1))) return false;
    if (advance) {
        if (p->layer || rq_tile.tile>=JG_ACTIVE_TILE_CAPACITY ||
            rq_tile.tile!=mr_tile+1 || mr_layers!=MRP_LAYERS-1)
            return false;
    } else
#endif
    if (p->layer!=mr_layers) return false;
    unsigned fan[MR_EMPTY]={0}, used=0, selected=0;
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
        if (e>=MR_EMPTY || fan[e] || !b->count || b->count>p->positions || !b->down_id)
            return false;
        mr_wave.batch[j]=e;
        used|=1u<<e;
        fan[e]=b->count;
    }
    for (unsigned e=0;e<MR_EMPTY;e++) mr_wave.slot_by_expert[e]=MR_EMPTY;
    for (unsigned i=0;i<MR_MAX_QUOTA;i++)
        mr_wave.prior[i]=mr_wave.next_id[i]=i<count ? mr_ready[slot+i] : MR_EMPTY;
#if JG_ACTIVE_DEMAND
    /* The repeated layers retain their first admitted assignments, even
     * when their live fanout changes. Final-layer experts are still cold. */
    if (rh.phase!=1 || !rq_tile.tile || layer==MRP_LAYERS-1) {
#endif
    mr_choose(fan,mr_wave.prior,mr_wave.next_id,count);
#if JG_ACTIVE_DEMAND
    }
#endif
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
#if JG_ACTIVE_DEMAND
    if (advance) {
        mr_tile=rq_tile.tile;
        mr_layers=0;
    }
    if (rh.phase==1 && mr_tile && layer<MRP_LAYERS-1) mr_initial[mr_tile-1][layer]=*record;
#endif
    for (unsigned e=0;e<MR_EMPTY;e++) record->fan[e]=fan[e];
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
#if JG_ACTIVE_DEMAND
        for (unsigned t=0;t<=(!i ? mr_tile : 0u);t++) {
        bool initial=!i && t<mr_tile;
        for (unsigned l=0;l<MRP_LAYERS-initial;l++) {
            const struct mr_record *r=initial ? &mr_initial[t][l] : &mr_records[i][l];
#else
        for (unsigned l=0;l<12;l++) {
            const struct mr_record *r=&mr_records[i][l];
#endif
            char prior[5], next[5], fan[25];
            for (unsigned j=0;j<MR_MAX_QUOTA;j++) {
                prior[j]=digits[r->prior[j]];
                next[j]=digits[r->next[j]];
            }
            prior[4]=next[4]=fan[24]='\0';
            for (unsigned e=0;e<MR_EMPTY;e++) fan[e]=digits[r->fan[e]];
#if JG_ACTIVE_DEMAND
            if (!i && mr_tile)
                debugf("TBLS,WAVE,i=1,tile=%u,l=%u,q=%u,prior=%s,next=%s,fan=%s\n",
                       t,l,(unsigned)(mr_start[l+1]-mr_start[l]),prior,next,fan);
            else
#endif
            debugf("TBLS,WAVE,i=%u,l=%u,q=%u,prior=%s,next=%s,fan=%s\n",
                   i+1,l,(unsigned)(mr_start[l+1]-mr_start[l]),prior,next,fan);
        }
#if JG_ACTIVE_DEMAND
        }
#endif
    }
}

/* Author · packed-lowering · Codex GPT-6 · 01a2c091-1523-7861-bdc8-8104ecd2c174 · trial-r79 */
