#ifndef T64_V8_IMAGE_C_ROUTER_H
#define T64_V8_IMAGE_C_ROUTER_H
/* Opt in after the planned LIST controller. Only the native GGUF router
 * callsite may grant these tickets. Norms and embedding retain scratch.
 * The caller owns SP/CPU release and the exact scratch or view RAM grant.
 * Bind after LIST open, finish before LIST close, retain the allocations
 * through handback. No address here grants hardware access by itself. */
#if !defined(T64_V8_IMAGE_C_ROLL_H) || !defined(V8C_ROLL_PLANNED)
#error "router residency requires a planned Image C session"
#endif

/* joint_router_resident.emit supplies the validated native descriptors. */
_Static_assert(V8C_ROUTER_LAYERS>0 && V8C_ROUTER_LAYERS<32 &&
               V8C_ROUTER_PARTS>0, "router mask or fragment count");

static struct {
    struct v8_image_c *owner;
    uint32_t base[V8C_ROUTER_LAYERS],guard[V8C_ROUTER_LAYERS][2];
    uint32_t ready,phase,layer,next,fills,hits;
    bool pending,started,hit,finished;
} v8c_router;

static inline bool v8c_router_pending(void) { return v8c_router.pending; }

/* Same four absolute PI windows as the expert solver. The solver supplies
 * twelve reserved payload starts and all other guarded allocations. */
static inline bool v8c_router_pool(uint32_t lo,uint32_t hi)
{
    return (lo>=0x10100000u && hi<=0x10800000u) ||
           (lo>=0x11b40000u && hi<=0x12000000u) ||
           (lo>=0x12020000u && hi<=0x12200000u) ||
           (lo>=0x12e00000u && hi<=0x13800000u);
}

static inline void v8c_router_bind(struct v8_image_c *c,const uint32_t base[V8C_ROUTER_LAYERS],
                                   const struct v8c_router_range *excluded,unsigned count)
{
    if (v8c_router.owner || !base || !excluded || !count) v8c_retain(c,300);
    v8c_roll_boundary(c);
    for (unsigned i=0;i<V8C_ROUTER_LAYERS;i++) {
        uint32_t p=base[i];
        if (p!=v8c_router_bases[i] || (p&2047u) || p<0x10100004u ||
            p>0x13800000u-V8C_ROUTER_BYTES-4u)
            v8c_retain(c,300);
        uint32_t lo=p-4,hi=p+V8C_ROUTER_BYTES+4;
        if (!v8c_router_pool(lo,hi)) v8c_retain(c,300);
        for (unsigned j=0;j<count;j++) {
            uint32_t a=excluded[j].lo,b=excluded[j].hi;
            if (a>=b || (lo<b && a<hi)) v8c_retain(c,300);
        }
        for (unsigned j=0;j<V8R_CREDITS;j++) {
            uint32_t a=v8c_roll_source(j);
            if (lo<a+V8R_SIZE+4 && a-4<hi) v8c_retain(c,300);
        }
        for (unsigned j=0;j<i;j++)
            if (lo<base[j]+V8C_ROUTER_BYTES+4 && base[j]-4<hi) v8c_retain(c,300);
    }
    v8c_router.owner=c;
    for (unsigned i=0;i<V8C_ROUTER_LAYERS;i++) {
        v8c_router.base[i]=base[i];
        v8c_router.guard[i][0]=v8c_peek(c,base[i]-4);
        v8c_router.guard[i][1]=v8c_peek(c,base[i]+V8C_ROUTER_BYTES);
    }
}

static inline void v8c_router_bind_plan(struct v8_image_c *c)
{
    v8c_router_bind(c,v8c_router_bases,v8c_router_excluded,
                    sizeof v8c_router_excluded/sizeof v8c_router_excluded[0]);
}

static inline void v8c_router_guards(struct v8_image_c *c,unsigned i)
{
    uint32_t p=v8c_router.base[i];
    if (v8c_peek(c,p-4)!=v8c_router.guard[i][0] ||
        v8c_peek(c,p+V8C_ROUTER_BYTES)!=v8c_router.guard[i][1])
        v8c_retain(c,301);
}

static inline void v8c_router_grant(struct v8_image_c *c,unsigned phase,unsigned layer,
                                    unsigned fragment,uint32_t file_first,uint32_t lba,
                                    uint32_t sectors,void *ram)
{
    v8c_roll_check(c);
    if (v8c_router.owner!=c || v8c_router.finished || v8c_router.pending ||
        !phase || phase<v8c_router.phase || layer>=V8C_ROUTER_LAYERS ||
        fragment>=V8C_ROUTER_PARTS || fragment!=v8c_router.next ||
        (fragment && (phase!=v8c_router.phase || layer!=v8c_router.layer)) ||
        file_first!=V8C_FIRST || lba!=v8c_router_parts[layer][fragment].lba ||
        sectors!=v8c_router_parts[layer][fragment].sectors || !v8c_admitted(lba,sectors) ||
        !ram || !v8c_landing(ram,sectors*512u) ||
        v8c_roll.posted!=v8c_roll.joined || v8c_roll.grant[0].key || v8c_roll.grant[1].key)
        v8c_retain(c,302);
    /* A repeated prefill tile may reuse a completed pair. A warm miss
     * indicates a missing fill, never permission for a speculative read. */
    bool hit=(v8c_router.ready & (1u<<layer))!=0;
    if (phase>1 && !hit) v8c_retain(c,303);
    v8c_router.phase=phase;
    v8c_router.layer=layer;
    v8c_router.hit=hit;
    v8c_router.pending=true;
    v8c_roll.serial_lba=lba;
    v8c_roll.serial_sectors=sectors;
    v8c_roll.serial_source=v8c_router.base[layer]+v8c_router_parts[layer][fragment].offset;
    v8c_roll.planned_ram=ram;
}

/* The caller runs its unchanged cache, PWD0 PI, ACK and boot restore
 * between begin and end. Keep the ordinary singleton counters inclusive. */
static inline void v8c_router_begin(struct v8_image_c *c,uint32_t lba,uint32_t sectors,
                                   void *ram,uint32_t *source,bool *hit)
{
    uint32_t start=v8c_clock();
    if (v8c_router.owner!=c || !v8c_router.pending || v8c_router.started ||
        !source || !hit || !ram || v8c_roll.planned_ram!=ram ||
        lba!=v8c_roll.serial_lba || sectors!=v8c_roll.serial_sectors)
        v8c_retain(c,304);
    v8c_roll.planned_ram=NULL;
    v8c_roll.serial_sectors=0;
    v8c_roll_boundary(c);
    v8c_roll.serial_sectors=sectors;
    v8c_router.started=true;
    *source=v8c_roll.serial_source;
    *hit=v8c_router.hit;
    if (!*hit) {
        v8c_roll_post(c,lba,sectors,*source,false);
        ++v8c_roll.singletons;
    }
    uint32_t selected=v8c_clock();
    c->select_ticks+=selected-start;
    v8c_roll.serial_select+=selected-start;
    if (!*hit) {
        v8c_roll_observe(c,v8c_roll.posted,true);
        uint32_t wait=v8c_clock()-selected;
        c->sd_ticks+=wait;
        v8c_roll.serial_wait+=wait;
    }
    if (v8c_peek(c,V8C_MODE)>>16!=0x5b06 || sc64aux_pi_reset_count()!=c->epoch)
        v8c_retain(c,259);
}

static inline void v8c_router_end(struct v8_image_c *c,uint32_t lba,uint32_t sectors,
                                 uint32_t source)
{
    if (v8c_router.owner!=c || !v8c_router.started || !v8c_router.pending ||
        sc64aux_pi_reset_count()!=c->epoch) v8c_retain(c,305);
    v8c_roll_serial_end(c,lba,sectors,source);
    if (!v8c_router.hit) {
        v8c_router_guards(c,v8c_router.layer);
        if (v8c_router.next+1==V8C_ROUTER_PARTS) v8c_router.ready|=1u<<v8c_router.layer;
        ++v8c_router.fills;
    } else ++v8c_router.hits;
    if (++v8c_router.next==V8C_ROUTER_PARTS) v8c_router.next=0;
    v8c_router.started=v8c_router.pending=false;
}

static inline void v8c_router_finish(struct v8_image_c *c)
{
    if (v8c_router.owner!=c || v8c_router.finished || v8c_router.pending ||
        v8c_router.next || v8c_router.ready!=(1u<<V8C_ROUTER_LAYERS)-1u)
        v8c_retain(c,306);
    v8c_roll_boundary(c);
    for (unsigned i=0;i<V8C_ROUTER_LAYERS;i++) v8c_router_guards(c,i);
    v8c_router.finished=true;
}
#endif
