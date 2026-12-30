/* Host backend for reusable, relocated Tick action templates. Included after n1.h. */
#include "joint_guest_consumer.h"
#include "n1_live_geometry.h"

struct live_fragment { unsigned source, offset, size; };

/* LIVE_TABLES */
struct live_read {
    uint8_t *dst;
    unsigned base, count, ready;
    struct live_fragment fragments[LIVE_MAX_FRAGMENTS];
    uint64_t sector;
    bool sd, hit, retained;
};

static uint8_t *live_arena;
static unsigned live_weight_high;
static uint8_t live_sector[512];
static unsigned live_next_site, live_rank=N1_TOPK;
static int live_layer;
struct live_receipt {
    const struct live_range *owner;
    unsigned base, ready;
    uint64_t generation;
};
struct live_operand {
    const struct live_range *range;
    const struct live_template *plan;
    struct live_read io;
    unsigned slot;
    struct live_receipt prior;
};
static struct live_operand live_operands[N1_TOPK];
static struct live_receipt live_owners[LIVE_RETAINED_COUNT ? LIVE_RETAINED_COUNT : 1];

static const struct live_range *live_catalog(unsigned source,unsigned size);
static const struct live_template *live_bind(struct live_read *io,unsigned source,
                                            unsigned size,bool expert);

static void live_require(bool allowed, const char *message)
{
    if (!allowed) {
        fprintf(stderr,"live N1: %s\n",message);
        abort();
    }
}

#define LIVE_ABI_ASSERT(name, size, alignment) \
    _Static_assert(LIVE_##name##_SIZE==(size) && LIVE_##name%(alignment)==0 \
                   && LIVE_RAM_ALIGNMENT%(alignment)==0,"live host ABI changed: " #name);
N1_LIVE_CPU_REGIONS(LIVE_ABI_ASSERT)
#undef LIVE_ABI_ASSERT

static void live_memory_init(void)
{
    void *memory=NULL;
    live_require(!posix_memalign(&memory,LIVE_RAM_ALIGNMENT,LIVE_RAM_BYTES),"arena allocation failed");
    live_arena=memory;
    memset(live_arena,0,LIVE_RAM_BYTES);
    for (unsigned i=0;i<sizeof(live_regions)/sizeof(*live_regions);++i) {
        const struct live_region *r=live_regions+i;
        memset(live_arena+r->base-LIVE_GUARD,0xa5,LIVE_GUARD);
        memset(live_arena+r->base+r->size,0xa5,LIVE_GUARD);
        printf("LIVE_MEMORY,%s,%u,%u\n",r->name,r->base,r->size);
    }
}

static void live_memory_check(void)
{
    for (unsigned i=0;i<sizeof(live_regions)/sizeof(*live_regions);++i) {
        const struct live_region *r=live_regions+i;
        for (unsigned j=0;j<LIVE_GUARD;++j)
            live_require(live_arena[r->base-LIVE_GUARD+j]==0xa5
                         && live_arena[r->base+r->size+j]==0xa5,"changed arena guard");
    }
}

static void live_route(int layer, int site, const int16_t *ids)
{
    enum { layers=sizeof(N1_EXPERT)/sizeof(*N1_EXPERT),
           experts=sizeof(*N1_EXPERT)/sizeof(**N1_EXPERT) };
    live_require(site==live_site && site==(int)live_next_site && site<N1_SITES
                 && layer==site%layers && live_rank==N1_TOPK,"unexpected route boundary");
    bool seen[experts]={false};
    for (unsigned i=0;i<N1_TOPK;++i) {
        int id=ids[i];
        live_require(id>=0 && id<experts && !seen[id],"invalid live route");
        seen[id]=true;
    }
    live_layer=layer;
    live_rank=0;
    ++live_next_site;
    printf("LIVE_ROUTE,%u,%d",position,site);
    for (unsigned i=0;i<N1_TOPK;++i) {
        int id=ids[i];
#ifdef N1_LIVE_REJECT_ROUTE
        if (!i) id=ids[1]; /* Exercise the independent live-demand check. */
#endif
        unsigned source=N1_EXPERT[layer][id];
        const struct live_range *range=live_catalog(source,LIVE_EXPERT_BYTES);
        live_require(range->layer==layer && range->id==id && range->source==source
                     && range->size==LIVE_EXPERT_BYTES,"router expert outside catalog");
        struct live_operand *op=live_operands+i;
        *op=(struct live_operand){.range=range,.slot=LIVE_RETAINED_COUNT};
        op->plan=live_bind(&op->io,source,range->size,true);
        for (unsigned slot=0;slot!=LIVE_RETAINED_COUNT;++slot) {
            if (live_owners[slot].owner!=range) continue;
            live_require(live_slots[slot].layer==layer,"retained owner crosses layer");
            op->io.hit=true;
            op->slot=slot;
            break;
        }
        printf(",%d",id);
    }
    puts("");
    /* Refresh from the first visit's live ranks. A slot needed by this visit
       keeps its owner for the full visit, including lower ranked consumers. */
    if (site<layers) {
        unsigned ranked=0;
        for (unsigned slot=0;slot!=LIVE_RETAINED_COUNT;++slot)
            ranked+=live_slots[slot].layer==layer;
        live_require(ranked<=N1_TOPK,"more retained slots than live ranks");
        bool reserved[LIVE_RETAINED_COUNT ? LIVE_RETAINED_COUNT : 1]={false};
        for (unsigned rank=0;rank<ranked;++rank) {
            struct live_operand *op=live_operands+rank;
            if (op->io.hit) continue;
            for (unsigned slot=0;slot!=LIVE_RETAINED_COUNT;++slot) {
                const struct live_range *owner=live_owners[slot].owner;
                if (live_slots[slot].layer!=layer || reserved[slot]
                    || (owner && seen[owner->id])) continue;
                op->slot=slot;
                reserved[slot]=true;
                break;
            }
        }
    }
    for (unsigned rank=0;rank<N1_TOPK;++rank) {
        struct live_operand *op=live_operands+rank;
        if (op->slot!=LIVE_RETAINED_COUNT)
            op->prior=live_owners[op->slot];
    }
}

static void live_visit_end(void)
{
    live_require(live_rank==N1_TOPK && live_next_site==(unsigned)live_site+1,
                 "visit returned without consuming its admitted route");
}

static int live_step(void *arg, const struct jg_action *action)
{
    struct live_read *io=arg;
    const struct live_fragment *f=io->fragments+action->request;
    uint8_t *landing=live_arena+io->base+f->offset;
    switch (action->opcode) {
    case JG_SD_ISSUE:
        return io->sd ? JG_DONE : JG_BAD;
    case JG_SD_READY:
        if (!io->sd) return JG_BAD;
        memcpy(live_sector,rows+io->sector,sizeof(live_sector));
        return JG_DONE;
    case JG_PI_ISSUE:
        if (io->hit) return JG_BAD;
        memcpy(landing,io->sd ? live_sector+f->source : cart+f->source,f->size);
        printf("LIVE_PI,%u,%u,%u,%u\n",io->sd,io->base,
               (unsigned)(landing-live_arena),f->size);
        return JG_DONE;
    case JG_PI_JOIN_RESTORE:
        io->ready |= 1u << action->request;
        return JG_DONE;
    case JG_RELEASE:
        return JG_DONE;
    case JG_USE:
        if (io->retained && io->ready != (1u << io->count)-1) return JG_BAD;
        memcpy(io->dst+f->offset,landing,io->sd ? N1_ROW_BYTES : f->size);
        return JG_DONE;
    default:
        return JG_BAD;
    }
}

static void live_execute(struct live_read *io,const struct live_template *plan)
{
    live_require(plan->base<=LIVE_RAM_BYTES && plan->capacity<=LIVE_RAM_BYTES-plan->base,
                 "template outside the landing arena");
    for (unsigned i=0;i<io->count;++i) {
        const struct live_fragment *f=io->fragments+i;
        live_require(f->offset<=plan->capacity && f->size<=plan->capacity-f->offset,
                     "fragment exceeds template");
    }
    struct jg_cursor cursor;
    struct jg_cart backing[LIVE_MAX_FRAGMENTS];
    struct jg_ram ram[LIVE_MAX_FRAGMENTS];
    for (unsigned i=0;i<io->count;++i) backing[i]=(struct jg_cart){.catalog=!io->sd};
    io->base=plan->base;
    jg_init(&cursor,io->count,backing,io->count,ram,io->count);
    if (io->hit)
        for (unsigned i=0;i<io->count;++i)
            if (io->ready & (1u << i))
                ram[i]=(struct jg_ram){.request=i,.state=JG_READY,.cart=i};
    live_require(jg_run(&cursor,plan->actions,plan->actions_count,live_step,io)==JG_DONE,
                 "generated action template rejected");
    if (!io->hit) printf("LIVE_TRANSFER,%u,%u\n",io->sd,io->count);
}

static const struct live_range *live_catalog(unsigned source,unsigned size)
{
    unsigned left=0,right=sizeof(live_ranges)/sizeof(*live_ranges);
    while (left<right) {
        unsigned mid=left+(right-left)/2;
        if (live_ranges[mid].source<=source) left=mid+1;
        else right=mid;
    }
    live_require(left!=0 && size!=0,"missing cart catalog object");
    const struct live_range *r=live_ranges+left-1;
    unsigned offset=source-r->source;
    live_require(offset<=r->size && size<=r->size-offset,"read outside cart catalog object");
    return r;
}

static const struct live_template *live_bind(struct live_read *io,unsigned source,
                                            unsigned size,bool expert)
{
    /* Relocate the contiguous PI layout using the live source's page cuts.
       The fragment count selects the generated actions and the landing. */
    for (unsigned offset=0;offset<size;) {
        unsigned at=source+offset, n=LIVE_PI_PAGE-at%LIVE_PI_PAGE;
        if (n>size-offset) n=size-offset;
        live_require(io->count<LIVE_MAX_FRAGMENTS && at%2==0 && n%2==0,
                     "cart demand outside template geometry");
        io->fragments[io->count++]=(struct live_fragment){at,offset,n};
        offset+=n;
    }
    const struct live_template *plan=(expert ? live_expert : live_other)+io->count-1;
    live_require(size<=plan->capacity && plan->base<=LIVE_RAM_BYTES
                 && size<=LIVE_RAM_BYTES-plan->base,"cart demand exceeds the planned landing");
    return plan;
}

static void live_retained_read(struct live_operand *op)
{
    const struct live_range *range=op->range;
    unsigned slot=op->slot;
    live_require(slot<LIVE_RETAINED_COUNT && live_slots[slot].layer==range->layer,
                 "expert outside ranked slot");
    const struct live_retained *recipe=range->retained;
    struct live_read *io=&op->io;
    live_require(recipe && recipe->count==io->count,"retained fragment count changed");
    for (unsigned i=0;i<io->count;++i) {
        const struct live_fragment *expected=recipe->fragments+i, *actual=io->fragments+i;
        live_require(expected->source==actual->source && expected->offset==actual->offset
                     && expected->size==actual->size,"retained fragment extent changed");
    }

    unsigned base=live_slots[slot].base;
    struct live_receipt *receipt=live_owners+slot;
    const struct live_range *owner=receipt->owner;
    live_require(owner==op->prior.owner && receipt->generation==op->prior.generation
                 && receipt->base==op->prior.base && receipt->ready==op->prior.ready,
                 "retained receipt changed after route admission");
    if (owner)
        live_require(owner->layer==range->layer && owner->retained && receipt->base==base
                     && receipt->ready==(1u << owner->retained->count)-1,
                     "retained slot lacks a complete ready receipt");
    live_require(io->hit==(owner==range),"retained owner differs from demand");
    struct live_template plan=io->hit ? recipe->hit : recipe->fill;
    live_require(plan.capacity==range->size,"retained payload extent changed");
    /* Arena placement checked the identical guarded extent at every ranked
       slot. The recipe's exact logical landings relocate as one assembly. */
    plan.base=base;
    io->retained=true;
    io->ready=io->hit ? receipt->ready : 0;
    if (!io->hit)
        *receipt=(struct live_receipt){0}; /* Retire the drained predecessor before PI. */
    live_execute(io,&plan);
    live_require(io->ready==(1u << io->count)-1,"retained read did not complete");
    /* jg_run has consumed and released every fragment. Publish the slot once,
       keeping the backing available for a later independently admitted read. */
    *receipt=(struct live_receipt){range,base,io->ready,op->prior.generation+!io->hit};
}

static void live_cart(void *dst,unsigned source,unsigned size)
{
    const struct live_range *r=live_catalog(source,size);
    uintptr_t begin=(uintptr_t)(live_arena+LIVE_weights), p=(uintptr_t)dst;
    bool in_weights=p>=begin && p-begin<=LIVE_weights_SIZE;
    if (in_weights) {
        unsigned offset=(unsigned)(p-begin);
        live_require(size<=LIVE_weights_SIZE-offset,"weight destination exceeds arena extent");
        if (offset+size>live_weight_high) live_weight_high=offset+size;
    }
    live_require(r->layer<0 || in_weights,"expert destination outside weight staging");
    if (r->layer<0) {
        struct live_read io={.dst=dst};
        const struct live_template *plan=live_bind(&io,source,size,false);
        live_execute(&io,plan);
        return;
    }
    live_require(live_site>=0 && live_site<N1_SITES && live_next_site==(unsigned)live_site+1
                 && live_rank<N1_TOPK && live_layer==r->layer,
                 "expert demand before its route");
    struct live_operand *op=live_operands+live_rank;
    live_require(r==op->range && source==r->source && size==r->size,
                 "expert demand differs from live route");
    printf("LIVE_BIND,%u,%d,%u,%d,%u\n",position,live_site,live_rank,r->id,source);
    op->io.dst=dst;
    if (op->slot==LIVE_RETAINED_COUNT) {
        live_execute(&op->io,op->plan);
    } else {
        live_retained_read(op);
        printf("LIVE_RETAIN,%u,%d,%u,%d,%u,%u,%u,%u\n",position,live_site,live_rank,
               r->id,r->source,op->slot,op->io.hit,op->io.count);
    }
    ++live_rank;
}

static void live_row(uint8_t *dst,uint32_t row,uint64_t source)
{
    _Static_assert(LIVE_ROW_BYTES==N1_ROW_BYTES,"live template must match the image's row layout");
    unsigned offset=(unsigned)(source%512);
    uint64_t sector=source-offset;
    const unsigned padded=(N1_ROW_BYTES+7u)/8u*8u;
    live_require(row<LIVE_ROW_COUNT && offset%2==0 && offset+padded<=512
                 && sector<=rows_bytes && 512<=rows_bytes-sector,"indexed row outside image extent");
    struct live_read io={.dst=dst,.count=1,.fragments={{offset,0,padded}},.sector=sector,.sd=true};
    live_execute(&io,&live_sd);
}
