/* Ordinary Image C live policy. The SDK's existing executor still owns
 * every consumer and arithmetic edge. Only gate row zero can be retained. */
enum { LR_LAYERS=12, LR_BYTES=28672, LR_STRIDE=0x7400 };
static struct lr_slot {
    uint32_t lba, before, after;
    unsigned expert;
    bool ready;
} lr_slots[LR_LAYERS];
static struct {
    unsigned layer, expert;
    uint32_t lba;
    bool active, requested, joined, hit;
} lr_wave;
static unsigned lr_hits, lr_fills, lr_replaced;

static uint32_t lr_cart(unsigned layer)
{
    return LR_CART_BASE + layer * LR_STRIDE;
}

static void lr_guard(struct v8_image_c *c, unsigned layer, bool check)
{
    struct lr_slot *s=lr_slots+layer;
    uint32_t base=lr_cart(layer);
    uint32_t before=v8c_peek(c,base-4), after=v8c_peek(c,base+LR_BYTES);
    if (check && (before!=s->before || after!=s->after)) v8c_retain(c,177);
    s->before=before;
    s->after=after;
}

static void lr_guards(struct v8_image_c *c, bool check)
{
    for (unsigned i=0; i<LR_LAYERS; ++i) lr_guard(c,i,check);
}

static unsigned lr_choose(const unsigned fan[24], const struct lr_slot *resident)
{
    unsigned best=24;
    for (unsigned i=0; i<24; ++i) {
        if (!fan[i]) continue;
        if (best==24 || fan[i]>fan[best] ||
            (fan[i]==fan[best] && resident->ready && resident->expert==i)) best=i;
    }
    return best;
}

/* Called only by the ordinary controller, before I/s and PI. A fresh fill
 * is unpublished until the executor later confirms the final consumers. */
static int lr_address(struct v8_image_c *c, uint32_t lba, unsigned n, void *ram,
                      unsigned *source, bool *hit)
{
    if (!lr_wave.active || owner!=5 || lba!=lr_wave.lba) return 0;
    if (n!=LR_BYTES/512u || lr_wave.requested || ram!=tbmd_packet())
        return v8c_fail(c,176);
    struct lr_slot *s=lr_slots+lr_wave.layer;
    lr_guard(c,lr_wave.layer,true);
    lr_wave.requested=true;
    *source=lr_cart(lr_wave.layer);
    *hit=s->ready && s->expert==lr_wave.expert && s->lba==lba;
    lr_wave.hit=*hit;
    if (!*hit) {
        if (s->ready) ++lr_replaced;
        s->ready=false;
    }
    return 3;
}

static void lr_join(struct v8_image_c *c)
{
    if (!lr_wave.requested || lr_wave.joined) v8c_retain(c,178);
    lr_wave.joined=true;
}

static void lr_commit(struct v8_image_c *c)
{
    if (!lr_wave.active || !lr_wave.requested || !lr_wave.joined || c->failure)
        v8c_retain(c,178);
    lr_guard(c,lr_wave.layer,true);
    struct lr_slot *s=lr_slots+lr_wave.layer;
    s->expert=lr_wave.expert;
    s->lba=lr_wave.lba;
    s->ready=true;
    if (!lr_wave.hit) ++lr_fills;
    lr_wave.active=false;
}

/* Author · packed-lowering · Codex GPT-6 · 01a2c091-1523-7861-bdc8-8104ecd2c174 · trial-r79 */
