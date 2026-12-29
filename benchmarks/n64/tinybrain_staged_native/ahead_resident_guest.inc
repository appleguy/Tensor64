/* The executor validates the live batch before invoking these callbacks.
 * Cart scratch becomes free after the current PI and restoration. The
 * RDRAM packet remains leased through every project and final fold. */
enum { AA_NEXT=16, AA_BYTES=28672 };
static volatile unsigned aa_mode=AA_MODE;
static const struct v8x_callbacks *aa_original;
static const struct v8x_op *aa_landing, *aa_next_op;
static struct aa_counts {
    unsigned cold, hit, fill, tail, serial, submitted, claimed, released, busy, ready;
    uint64_t issue, project, sample, busy_window, wait, window;
} aa_counts[5];
static uint32_t aa_live_tick;

static bool aa_read(void *ctx, const struct v8x_batch *batch, const struct v8x_op *op,
                    const void **payload)
{
    if (!MR_SP_JOINED || aa_landing || (aa_next_op && aa_next_op!=op))
        v8c_retain(&controller,180);
    bool prefetched=aa_next_op!=NULL;
    uint64_t sd_before=controller.sd_ticks;
    if (!aa_original->read(ctx,batch,op,payload)) return false;
    if (!MR_SP_JOINED || v8c_tuple()!=V8C_BOOT || *payload!=tbmd_packet())
        v8c_retain(&controller,180);
    struct aa_counts *counts=&aa_counts[rh.phase];
    if (prefetched) {
        ++counts->claimed;
        counts->wait+=controller.sd_ticks-sd_before;
        aa_next_op=NULL;
    }
    aa_landing=op;
    unsigned ordinal=(unsigned)(op-batch->ops);
    unsigned slot=mr_wave.slot_by_expert[batch->expert];
    if (!ordinal) ++counts->cold;
    unsigned next=ahead_next(ordinal);
    if (next==AA_NEXT) {
        ++counts->tail;
    } else if (next!=ordinal+1 || next>=V8X_BANDS) {
        v8c_retain(&controller,180);
    } else if (slot<mr_wave.count) {
        if (mr_wave.prior[slot]==batch->expert) ++counts->hit;
        else ++counts->fill;
    } else if (aa_mode!=1) {
        ++counts->serial;
    } else {
        const struct v8x_op *n=batch->ops+next;
        if (op->ram!=n->ram || n->predecessor!=op->op_id || n->backing_bytes!=AA_BYTES ||
            n->valid_bytes!=28416 || (n->image_offset&511u))
            v8c_retain(&controller,180);
        uint32_t begin=v8c_clock();
        aa_start_transport(V8C_PACKED_FIRST+n->image_offset/512u, AA_BYTES/512u);
        counts->issue+=v8c_clock()-begin;
        aa_next_op=n;
        ++counts->submitted;
    }
    aa_live_tick=v8c_clock();
    return true;
}

static bool aa_release(void *ctx, const struct v8x_op *op)
{
    if (aa_landing!=op || !MR_SP_JOINED) v8c_retain(&controller,180);
    if (!aa_original->release(ctx,op)) return false;
    struct aa_counts *counts=&aa_counts[rh.phase];
    uint32_t observed=v8c_clock(), project=observed-aa_live_tick;
    counts->project+=project;
    ++counts->released;
    if (aa_next_op) {
        counts->window+=project;
        if (aa_release_transport()) ++counts->ready;
        else {
            ++counts->busy;
            counts->busy_window+=project;
        }
        counts->sample+=v8c_clock()-observed;
    }
    aa_landing=NULL;
    return true;
}

static void aa_report(unsigned phases)
{
    for (unsigned i=1;i<=phases;i++) {
        const struct aa_counts *a=&aa_counts[i];
        debugf(AA_TAG ",AHEAD,i=%u,cold=%u,hit=%u,fill=%u,tail=%u,serial=%u,submit=%u,claim=%u,release=%u,busy=%u,ready=%u,issue=%llu,project=%llu,sample=%llu,busy_window=%llu,wait=%llu,window=%llu\n",
               i,a->cold,a->hit,a->fill,a->tail,a->serial,a->submitted,a->claimed,a->released,a->busy,a->ready,
               (unsigned long long)a->issue,(unsigned long long)a->project,(unsigned long long)a->sample,
               (unsigned long long)a->busy_window,(unsigned long long)a->wait,(unsigned long long)a->window);
    }
}

/* Author · packed-lowering · Codex GPT-6 · 01a2c091-1523-7861-bdc8-8104ecd2c174 · trial-r79 */
