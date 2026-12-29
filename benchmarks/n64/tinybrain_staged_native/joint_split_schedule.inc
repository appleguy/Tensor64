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
    switch (a->opcode) {
    case JG_SD_ISSUE:
        if (a->request!=js.wanted && js.consumed) return JG_PAUSE;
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
    if (hit || (kind!=1 && kind!=2)) return false;
    unsigned i=kind==1 ? rh.visited : rq.visited;
    const struct jc_stream *stream=kind==1 ? &jc_head : &jc_attention;
    const struct js_chunk *chunks=kind==1 ? js_head : js_attention;
    if (i>=stream->count) v8c_retain(c,276);
    const struct js_chunk *chunk=chunks+(kind==1 ? js_head_index[i] : js_attention_index[i]);
    if (js.chunk && js.chunk!=chunk) v8c_retain(c,276);
    if (!chunk->actions) return false;
    const struct jc_packet *p=stream->packets+i;
    if (p->lba!=lba || p->source!=source || p->bytes!=bytes ||
        ram!=tbmd_packet() || c!=&controller || jc.packet)
        v8c_retain(c,276);
    if (!js.chunk) {
        if (i!=chunk->first || v8c_roll_split_owned()) v8c_retain(c,276);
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
        stats->filled+=js.chunk->count;
        stats->fills+=js.chunk->count;
        stats->fill_bytes+=bytes;
        js.chunk=NULL;
    } else if (rc!=JG_PAUSE || js.chunk->actions[js.cursor.next].request!=js.wanted+1 ||
               (js.chunk->actions[js.cursor.next].opcode!=JG_SD_READY &&
                js.chunk->actions[js.cursor.next].opcode!=JG_SD_ISSUE))
        v8c_retain(&controller,276);
    return true;
}

/* Author · packed-lowering · Codex GPT-6 · trial-r79.1 */
