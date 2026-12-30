/* V8 bindings for cold staging. Callback return leaves one landing leased
 * until the actual arithmetic consumer reports its last use. */
struct jc_packet {
    uint32_t lba, source, bytes;
    const struct jg_action *rows;
    uint8_t count;
};
struct jc_stream {
    const struct jc_packet *packets;
    size_t count;
};
/* JC_TABLES */
static struct {
    struct jg_cursor cursor;
    struct jg_cart cart;
    struct jg_ram ram;
    const struct jc_packet *packet;
    bool restored, consumed;
    unsigned owner, bytes;
} jc;

static int jc_step(void *ctx,const struct jg_action *a)
{
    (void)ctx;
    switch (a->opcode) {
    case JG_PI_ISSUE:
        return jc.restored ? JG_DONE : JG_PAUSE;
    case JG_USE:
        return jc.consumed ? JG_DONE : JG_PAUSE;
    default:
        return JG_DONE;
    }
}
static void jc_run(int status, unsigned opcode)
{
    if (jg_run(&jc.cursor,jc.packet->rows,jc.packet->count,jc_step,NULL)!=status ||
        (status==JG_PAUSE && jc.packet->rows[jc.cursor.next].opcode!=opcode))
        v8c_retain(&controller,232);
}

static void jc_cold(int kind,bool hit,unsigned lba,unsigned source,unsigned bytes,void *ram)
{
    if (jc.packet) v8c_retain(&controller,232);
    if (!kind || hit) return;
    const struct jc_stream *stream;
    unsigned i;
    if (kind==1) {
        stream=&jc_head;
        i=rh.visited;
    } else if (kind==2) {
        stream=&jc_attention;
        i=rq_index();
#if JG_ACTIVE_DEMAND
        if (!rq_cold_range(i,1)) v8c_retain(&controller,232);
#endif
    } else if (kind==4) {
        if (mr_wave.layer>=sizeof jc_expert/sizeof jc_expert[0])
            v8c_retain(&controller,232);
        stream=jc_expert+mr_wave.layer;
        i=mr_wave.next%MR_BANDS;
        unsigned e=mr_wave.batch[mr_wave.next/MR_BANDS];
        unsigned s=mr_wave.slot+mr_wave.slot_by_expert[e];
        struct mrd_transfer packet;
        unsigned expected;
        if (!mrd_lookup(mr_wave.layer,e,i,&packet) ||
            !mrp_source(s,packet.offset,packet.padded,&expected) ||
            packet.lba!=lba || packet.padded!=bytes || expected!=source)
            v8c_retain(&controller,232);
    } else {
        v8c_retain(&controller,232);
        return;
    }
    if (i>=stream->count || (uintptr_t)ram!=(uintptr_t)tbmd_packet())
        v8c_retain(&controller,232);
    const struct jc_packet *packet=stream->packets+i;
    if (bytes!=packet->bytes || (packet->lba && packet->lba!=lba) ||
        (packet->source && packet->source!=source))
        v8c_retain(&controller,232);
    jc.packet=packet;
    jc.owner=kind;
    jc.bytes=bytes;
    jc.restored=jc.consumed=false;
    jc.cart=(struct jg_cart){0};
    jg_init(&jc.cursor,1,&jc.cart,1,&jc.ram,1);
    jc_run(JG_PAUSE,JG_PI_ISSUE);
}

static bool jc_restored(void)
{
    if (!jc.packet) return false;
    jc.restored=true;
    jc_run(JG_PAUSE,JG_USE);
    return true;
}

void jc_release(void)
{
    if (!jc.packet) return;
    if (!jc.restored || !MR_SP_JOINED || v8c_tuple()!=V8C_BOOT)
        v8c_retain(&controller,232);
    jc.consumed=true;
    jc_run(JG_DONE,0);
    if (jc.owner==1) rh_publish(false,jc.bytes);
    else if (jc.owner==2) {
#if JG_ACTIVE_DEMAND
        unsigned i=rq_index();
        if (!jc.cart.retained || !rq_cold_range(i,1) || jc.packet!=jc_attention.packets+i)
            v8c_retain(&controller,232);
        rq_keep(i,1);
#endif
        ++rq.visited;
        ++rq.filled;
        ++rq.fills;
        rq.fill_bytes+=jc.bytes;
    } else mr_join(jc.owner,false,jc.bytes);
    jc.packet=NULL;
}

/* Author · packed-lowering · Codex GPT-6 · trial-r79.1 */
