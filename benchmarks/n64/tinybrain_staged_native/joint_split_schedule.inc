/* Dense cold V8 binding. The shared cursor owns the action order. */
struct js_chunk {
    unsigned first, count;
    const struct jg_action *actions;
    unsigned length;
};
/* JS_TABLES */
static struct {
    struct jg_cursor cursor;
    struct jg_cart carts[JS_CARTS];
    struct jg_ram ram;
    const struct js_chunk *chunk;
    const struct jc_stream *stream;
    unsigned kind, wanted;
    void *landing;
    bool consumed;
#ifdef JS_EXPERT
    unsigned layer, expert, slot, wave_first;
    struct v8c_roll_transfer transfer[JS_CARTS];
#endif
} js;

/* The resolver may visit a released prefix, but a fault before terminal
 * KEEP must leave the whole chunk invisible to resident reads. */
static unsigned js_committed_prefix(unsigned kind,unsigned visited)
{
    return js.chunk && js.kind==kind ? js.chunk->first : visited;
}

static int js_step(void *ctx,const struct jg_action *a)
{
    struct v8_image_c *c=ctx;
    unsigned i=js.chunk->first+a->request;
    const struct jc_packet *p=js.stream->packets+i;
    struct v8c_roll_transfer t={
        .key=i+1+(js.kind==1 ? jc_attention.count : 0), .lba=p->lba, .sectors=p->bytes/512u,
        .source=p->source, .ram=js.landing
    };
#ifdef JS_EXPERT
    if (js.kind==4) t=js.transfer[a->request];
#endif
    switch (a->opcode) {
    case JG_SD_ISSUE:
        if (a->request!=js.wanted && js.consumed) return JG_PAUSE;
#ifdef JS_EXPERT
        if (js.kind==4) mr_guard(c,js.slot,true);
#endif
        v8c_roll_split_submit(c,&t);
        break;
    case JG_SD_READY:
        if (a->request!=js.wanted) return JG_PAUSE;
        v8c_roll_split_ready(c,&t);
        break;
    case JG_PI_ISSUE:
        v8c_roll_split_start(c,&t);
        break;
    case JG_PI_JOIN_RESTORE:
        v8c_roll_split_join(c,&t);
        jvs_bytes+=p->bytes;
        break;
    case JG_USE:
        if (!js.consumed) return JG_PAUSE;
        break;
    case JG_RELEASE:
        v8c_roll_split_release(c,&t);
        if (js.kind==1) ++rh.visited;
#ifdef JS_EXPERT
        else if (js.kind==4) ++mr_wave.next;
#endif
        else ++rq.visited;
        break;
    case JG_KEEP:
        break; /* The immutable cart packet stays resident after RELEASE. */
    default:
        return JG_BAD;
    }
    return JG_DONE;
}

static int js_run(struct v8_image_c *c)
{
    return jg_run(&js.cursor,js.chunk->actions,js.chunk->length,js_step,c);
}

static bool js_cold(struct v8_image_c *c,int kind,bool hit,unsigned lba,
                    unsigned source,unsigned bytes,void *ram)
{
    if (js.chunk && (hit || js.kind!=(unsigned)kind || !js.consumed))
        v8c_retain(c,276);
    if (hit) return false;
    unsigned i;
    const struct jc_stream *stream;
    const struct js_chunk *chunk;
#ifdef JS_EXPERT
    if (kind==4) {
        if (mr_wave.layer>=sizeof js_experts/sizeof js_experts[0])
            v8c_retain(c,276);
        i=mr_wave.next%MR_BANDS;
        stream=jc_expert+mr_wave.layer;
        chunk=js_experts[mr_wave.layer].chunks+js_experts[mr_wave.layer].index[i];
    } else
#endif
    {
        if (kind!=1 && kind!=2) return false;
        i=kind==1 ? rh.visited : rq_index();
        stream=kind==1 ? &jc_head : &jc_attention;
        if (i>=stream->count) v8c_retain(c,276);
        chunk=kind==1 ? js_head+js_head_index[i] : js_attention+js_attention_index[i];
    }
    if (js.chunk && js.chunk!=chunk) v8c_retain(c,276);
    if (!chunk->actions) return false;
    const struct jc_packet *p=stream->packets+i;
    if (p->bytes!=bytes || ram!=tbmd_packet() || c!=&controller || jc.packet)
        v8c_retain(c,276);
#ifdef JS_EXPERT
    if (kind==4) {
        unsigned expert=mr_wave.batch[mr_wave.next/MR_BANDS];
        unsigned id=mr_wave.slot_by_expert[expert], slot=mr_wave.slot+id;
        if (id>=mr_wave.count || mr_wave.next_id[id]!=expert || mr_ready[slot]!=MR_EMPTY ||
            (js.chunk && (js.layer!=mr_wave.layer || js.expert!=expert || js.slot!=slot ||
                         mr_wave.next!=js.wave_first+i-chunk->first)))
            v8c_retain(c,276);
        if (!js.chunk) {
            if (i!=chunk->first) v8c_retain(c,276);
            js.layer=mr_wave.layer;
            js.expert=expert;
            js.slot=slot;
            js.wave_first=mr_wave.next;
            for (unsigned j=0;j<chunk->count;j++) {
                struct mrd_transfer packet;
                unsigned dest;
                if (!mrd_lookup(js.layer,expert,i+j,&packet) ||
                    !mr_slot_source(slot,&packet,&dest) ||
                    packet.padded!=stream->packets[i+j].bytes || (mr_wave.joined[id]&(1u<<(i+j))))
                    v8c_retain(c,276);
                js.transfer[j]=(struct v8c_roll_transfer){
                    .key=js.wave_first+j+1, .lba=packet.lba, .sectors=packet.sectors,
                    .source=dest,.ram=ram
                };
            }
        }
        const struct v8c_roll_transfer *t=js.transfer+i-chunk->first;
        if (t->lba!=lba || t->source!=source || t->ram!=ram) v8c_retain(c,276);
    } else
#endif
    if (p->lba!=lba || p->source!=source) v8c_retain(c,276);
    if (!js.chunk) {
        if (i!=chunk->first || v8c_roll_split_owned()) v8c_retain(c,276);
#if JG_ACTIVE_DEMAND
        if (kind==2 && !rq_cold_range(i,chunk->count)) v8c_retain(c,276);
#endif
        for (unsigned j=0;j<chunk->count;j++) js.carts[j]=(struct jg_cart){0};
        jg_init(&js.cursor,chunk->count,js.carts,chunk->count,&js.ram,1);
        js.chunk=chunk;
        js.stream=stream;
        js.landing=ram;
        js.kind=kind;
    }
    js.wanted=i-chunk->first;
    js.consumed=false;
    if (js_run(c)!=JG_PAUSE || chunk->actions[js.cursor.next].opcode!=JG_USE ||
        chunk->actions[js.cursor.next].request!=js.wanted)
        v8c_retain(c,276);
    return true;
}

static bool js_release(void)
{
    if (!js.chunk) return false;
    if (js.consumed || !MR_SP_JOINED || v8c_tuple()!=V8C_BOOT)
        v8c_retain(&controller,276);
    js.consumed=true;
    int rc=js_run(&controller);
    if (js.wanted+1==js.chunk->count) {
        if (rc!=JG_DONE || v8c_roll_split_owned()) v8c_retain(&controller,276);
        __typeof__(rh) *stats=js.kind==1 ? &rh : &rq;
        unsigned bytes=0;
        for (unsigned i=0;i<js.chunk->count;i++) {
            if (!js.carts[i].retained) v8c_retain(&controller,276);
            bytes+=js.stream->packets[js.chunk->first+i].bytes;
        }
#ifdef JS_EXPERT
        if (js.kind==4) {
            for (unsigned i=0;i<js.chunk->count;i++)
                mr_join_at(4,false,js.stream->packets[js.chunk->first+i].bytes,js.wave_first+i);
        } else
#endif
        {
        stats->filled+=js.chunk->count;
        stats->fills+=js.chunk->count;
        stats->fill_bytes+=bytes;
        }
#if JG_ACTIVE_DEMAND
        const struct js_chunk *done=js.chunk;
#endif
        js.chunk=NULL;
#if JG_ACTIVE_DEMAND
        if (js.kind==2) rq_keep(done->first,done->count);
#endif
    } else if (rc!=JG_PAUSE || js.chunk->actions[js.cursor.next].request!=js.wanted+1 ||
               (js.chunk->actions[js.cursor.next].opcode!=JG_SD_READY &&
                js.chunk->actions[js.cursor.next].opcode!=JG_SD_ISSUE))
        v8c_retain(&controller,276);
    return true;
}

/* Author · packed-lowering · Codex GPT-6 · trial-r79.1 */
