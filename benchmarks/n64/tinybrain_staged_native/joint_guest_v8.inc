/* The model-specific adapter binds one already routed bypass expert, or
 * the complete immutable resident head. Only rows choose request/slot/order. */
enum { JV_GATE=1, JV_DOWN, JV_HEAD };
#define JV_LEN(a) (sizeof(a)/sizeof((a)[0]))
typedef const void *(*jv_fetch)(unsigned,unsigned,unsigned,unsigned,unsigned);
static struct {
    struct jg_cursor cursor;
    struct jg_cart cart[1];
    struct jg_ram ram[2];
    const struct jg_action *rows;
    size_t count;
    unsigned kind, layer, expert, wanted, slot;
    const struct v8x_batch *batch;
    jv_fetch fetch;
    unsigned cols, format;
    const void *payload;
    bool pull;
} jv;
static const struct v8x_callbacks *aa_original;
static struct jv_counts {
    unsigned sd,early,ready,pi,overlap,join,use,release,slot0,slot1;
} jv_counts[5];

static void jv_begin(unsigned kind,const struct jg_action *rows,size_t count,
                     unsigned requests,unsigned rams)
{
    if (jv.kind || !MR_SP_JOINED || v8c_ahead_pending() || v8c_hp_pending())
        v8c_retain(&controller,232);
    jv.kind=kind;
    jv.rows=rows;
    jv.count=count;
    jv.cart[0]=(struct jg_cart){.catalog=kind==JV_HEAD};
    jg_init(&jv.cursor,requests,jv.cart,1,jv.ram,rams);
}

static void *jv_ram(unsigned slot)
{
    return slot ? hp_second : tbmd_packet();
}

static bool jv_bind(const struct jg_action *a,unsigned *lba,unsigned *sectors)
{
    if (jv.kind==JV_HEAD) {
        *lba=hp_lba(a->request);
        *sectors=hp_sectors(a->request);
        return owner==9 && rh.filled==HP_COUNT && *sectors &&
               hp_cart(a->request)>=RH_CART &&
               hp_cart(a->request)<=RH_END-*sectors*512u;
    }
    if (!mr_wave.active || mr_wave.layer!=jv.layer || jv.expert>=MR_EMPTY ||
        mr_wave.slot_by_expert[jv.expert]<mr_wave.count || a->ram)
        return false;
#ifdef T64_JOINT_DESCRIPTION_V8
    unsigned first=jv.kind==JV_GATE ? 0 : MRD_GATE_PACKETS;
    unsigned count=jv.kind==JV_GATE ? MRD_GATE_PACKETS : MRD_DOWN_PACKETS;
    struct mrd_transfer packet;
    if (a->request>=count || !mrd_lookup(jv.layer,jv.expert,first+a->request,&packet))
        return false;
    if (jv.kind==JV_GATE) {
        const struct v8x_op *op=jv.batch->ops+a->request;
        unsigned role=packet.role==MRD_GATE ? V8A_GATE : V8A_UP;
        if (op->role!=role || op->row_start!=packet.row ||
            op->valid_bytes!=packet.valid || op->backing_bytes!=packet.padded ||
            op->image_offset%MRD_SECTOR_BYTES ||
            V8C_PACKED_FIRST+op->image_offset/MRD_SECTOR_BYTES!=packet.lba)
            return false;
    } else if (packet.sectors!=down_sectors(jv.layer)) {
        return false;
    }
    *lba=packet.lba;
    *sectors=packet.sectors;
#else
    if (jv.kind==JV_GATE) {
        const struct v8x_op *op=jv.batch->ops+a->request;
        if ((op->image_offset&511u) || op->valid_bytes!=28416 || op->backing_bytes!=28672)
            return false;
        *lba=V8C_PACKED_FIRST+op->image_offset/512u;
        *sectors=op->backing_bytes/512u;
    } else {
        *sectors=mr_map[jv.layer].down;
        *lba=mr_map[jv.layer].lba[2]+(jv.expert*DOWN_COUNT+a->request)*(*sectors);
        if (*sectors!=down_sectors(jv.layer)) return false;
    }
#endif
    return v8c_admitted(*lba,*sectors);
}

static int jv_step(void *ctx,const struct jg_action *a)
{
    struct jv_counts *counts=&jv_counts[rh.phase];
    if (!jv.pull && a->opcode!=JG_USE && a->opcode!=JG_RELEASE) return JG_PAUSE;
    if (jv.pull && a->opcode==JG_USE)
        return a->request==jv.wanted ? JG_PAUSE : JG_BAD;
    unsigned lba,sectors;
    if (!jv_bind(a,&lba,&sectors)) return JG_BAD;
    void *ram=jv_ram(a->ram);
    int rc=0;
    switch (a->opcode) {
    case JG_SD_ISSUE:
        if (!MR_SP_JOINED || v8c_hp_pending() || jv.kind==JV_HEAD) return JG_BAD;
        rc=v8c_ahead_submit(&controller,lba,sectors);
        ++counts->sd;
        if (a->request!=jv.wanted) ++counts->early;
        break;
    case JG_SD_READY: {
        if (!MR_SP_JOINED || !v8c_ahead_pending()) return JG_BAD;
        v8c_ahead_expect(&controller,lba,sectors);
        /* Keep the posted ticket for the existing ordinary reader's claim. */
        tbmt_read_begin();
        uint32_t began=v8c_clock();
        while (!v8c_ahead_poll(&controller)) {}
        controller.sd_ticks+=v8c_clock()-began;
        tbmt_read_end();
        --clocks[phase_index][owner].reads;
        ++counts->ready;
        break;
    }
    case JG_PI_ISSUE:
        if (!MR_SP_JOINED) return JG_BAD;
        if (jv.kind==JV_HEAD) {
            tbmt_read_begin();
            rc=v8c_hp_start(&controller,lba,sectors,hp_cart(a->request),ram);
            tbmt_read_end();
            --clocks[phase_index][owner].reads;
            if (a->request!=jv.wanted) ++counts->overlap;
        } else if (a->request!=jv.wanted || !v8c_ahead_pending() ||
                   !v8c_ahead.ready) {
            return JG_BAD;
        } else {
            /* Ordinary SD PI is fused in the reader. The stream may not
             * place any intervening action between its issue and join. */
            size_t next=jv.cursor.next+1;
            if (next>=jv.count || jv.rows[next].opcode!=JG_PI_JOIN_RESTORE ||
                jv.rows[next].request!=a->request || jv.rows[next].ram!=a->ram ||
                jv.rows[next].cart!=a->cart) return JG_BAD;
            if (jv.kind==JV_GATE) {
                if (!aa_original->read(ctx,jv.batch,jv.batch->ops+a->request,&jv.payload))
                    return JG_FAULT;
            } else {
                jv.payload=jv.fetch(jv.layer,jv.expert,a->request*64u,jv.cols,jv.format);
                if (!jv.payload) return JG_FAULT;
            }
        }
        ++counts->pi;
        break;
    case JG_PI_JOIN_RESTORE:
        if (jv.kind==JV_HEAD) {
            tbmt_read_begin();
            rc=v8c_hp_join(&controller,lba,sectors,hp_cart(a->request),ram);
            if (rc) return JG_FAULT;
            rh_publish(true,sectors*512u);
            packet_ready(&controller,ram,sectors*512u);
            tbmt_read_end();
            jv.payload=ram;
        }
        if (v8c_tuple()!=V8C_BOOT || jv.payload!=ram || !MR_SP_JOINED) return JG_BAD;
        jv.slot=a->ram;
        ++counts->join;
        if (a->ram) ++counts->slot1;
        else ++counts->slot0;
        break;
    case JG_USE:
        if (a->request!=jv.wanted || a->ram!=jv.slot || !MR_SP_JOINED)
            return JG_BAD;
        ++counts->use;
        break;
    case JG_RELEASE:
        if (a->request!=jv.wanted || a->ram!=jv.slot || !MR_SP_JOINED)
            return JG_BAD;
        ++counts->release;
        break;
    default:
        return JG_BAD;
    }
    return rc ? JG_FAULT : JG_DONE;
}

static const void *jv_read(void *ctx,unsigned request)
{
    if (!jv.kind || jv.pull || request!=jv.cursor.used || jv.payload)
        v8c_retain(&controller,232);
    jv.pull=true;
    jv.wanted=request;
    if (jg_run(&jv.cursor,jv.rows,jv.count,jv_step,ctx)!=JG_PAUSE ||
        jv.rows[jv.cursor.next].opcode!=JG_USE || !jv.payload)
        v8c_retain(&controller,232);
    return jv.payload;
}

static void jv_release(void *ctx)
{
    if (!jv.kind || !jv.pull || !jv.payload) v8c_retain(&controller,232);
    jv.pull=false;
    int rc=jg_run(&jv.cursor,jv.rows,jv.count,jv_step,ctx);
    jv.payload=NULL;
    if (rc==JG_DONE) {
        if (v8c_ahead_pending() || v8c_hp_pending()) v8c_retain(&controller,232);
        jv.kind=0;
    } else if (rc!=JG_PAUSE) {
        v8c_retain(&controller,232);
    }
}

bool hp_open(void)
{
    if (rh.phase<=1) return false;
    if (owner!=9 || rh.phase>4 || rh.filled!=HP_COUNT || rh.visited)
        v8c_retain(&controller,232);
    uintptr_t one=(uintptr_t)tbmd_packet(), two=(uintptr_t)hp_second;
    if (((one|two)&63u) || !(one+65536u<=two || two+65536u<=one))
        v8c_retain(&controller,232);
    if (JV_HEAD_RAM==2)
        jv_begin(JV_HEAD,jg_head_two,JV_LEN(jg_head_two),HP_COUNT,2);
    else
        jv_begin(JV_HEAD,jg_head_one,JV_LEN(jg_head_one),HP_COUNT,1);
    return true;
}
const void *hp_read(unsigned i) { return jv_read(NULL,i); }
void hp_release(void) { jv_release(NULL); }
void hp_close(void) { if (jv.kind || rh.visited!=HP_COUNT) v8c_retain(&controller,232); }
void hp_abort(void)
{
    if (jv.kind==JV_HEAD || v8c_hp_pending()) v8c_retain(&controller,232);
}
void jv_finish(void)
{
    if (jv.kind || v8c_hp_pending() || v8c_ahead_pending()) v8c_retain(&controller,232);
}

static bool aa_read(void *ctx,const struct v8x_batch *batch,const struct v8x_op *op,
                    const void **payload)
{
    if (mr_wave.slot_by_expert[batch->expert]<mr_wave.count)
        return aa_original->read(ctx,batch,op,payload);
    if (!jv.kind) {
        jv_begin(JV_GATE,jg_gate,JV_LEN(jg_gate),V8X_BANDS,1);
        jv.batch=batch;
        jv.layer=mr_wave.layer;
        jv.expert=batch->expert;
    }
    if (jv.kind!=JV_GATE || jv.batch!=batch) v8c_retain(&controller,232);
    *payload=jv_read(ctx,(unsigned)(op-batch->ops));
    return true;
}
static bool aa_release(void *ctx,const struct v8x_op *op)
{
    if (!aa_original->release(ctx,op)) return false;
    if (jv.kind==JV_GATE) {
        if (op!=jv.batch->ops+jv.wanted) v8c_retain(&controller,232);
        jv_release(ctx);
    }
    return true;
}

const void *jv_down(unsigned layer,unsigned expert,unsigned row,unsigned cols,
                    unsigned format,jv_fetch fetch)
{
    if (!mr_wave.active || layer!=mr_wave.layer || expert>=MR_EMPTY ||
        row%64u || row/64u>=DOWN_COUNT) v8c_retain(&controller,232);
    if (mr_wave.slot_by_expert[expert]<mr_wave.count)
        return fetch(layer,expert,row,cols,format);
    if (!jv.kind) {
        if (down_sectors(layer)==37)
            jv_begin(JV_DOWN,jg_down_q4,JV_LEN(jg_down_q4),DOWN_COUNT,1);
        else if (down_sectors(layer)==53)
            jv_begin(JV_DOWN,jg_down_half,JV_LEN(jg_down_half),DOWN_COUNT,1);
        else v8c_retain(&controller,232);
        jv.layer=layer;
        jv.expert=expert;
        jv.cols=cols;
        jv.format=format;
        jv.fetch=fetch;
    }
    if (jv.kind!=JV_DOWN || jv.expert!=expert) v8c_retain(&controller,232);
    return jv_read(NULL,row/64u);
}
void jv_down_release(void) { if (jv.kind==JV_DOWN) jv_release(NULL); }

static void jv_report(unsigned phases)
{
    for (unsigned i=1;i<=phases;i++) {
        const struct jv_counts *a=&jv_counts[i];
        debugf(TAG ",JOINT,i=%u,sd=%u,early=%u,ready=%u,pi=%u,overlap=%u,join=%u,use=%u,release=%u,slot0=%u,slot1=%u\n",
               i,a->sd,a->early,a->ready,a->pi,a->overlap,a->join,a->use,a->release,a->slot0,a->slot1);
    }
}

/* Author · packed-lowering · Codex GPT-6 · 01a2c091-1523-7861-bdc8-8104ecd2c174 · trial-r79 */
