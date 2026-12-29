#else
#include <rsp.h>
static bool compact=false,irq_saved,irq_enabled;
static unsigned used,boot_tuple,start;
static struct tb_pk_input gate_vector;
enum { PACKETS=CHANGING?64:N };
static _Alignas(64) uint8_t resident[PACKETS][CAP];
static _Alignas(64) struct { uint32_t lo[16]; uint8_t data[CAP]; uint32_t hi[16]; } landing;
static float x[768],reference_rows[PACKETS][64];
static struct { uint32_t lo[4]; float y[N][64]; uint32_t hi[4]; } result_rows[4];
/* CLOCKS */
/* READER */
/* GATE */
static struct v8x_storage storage;
static const struct v8a_route route={1,{2,14,9,7}};
static const uint32_t position_id=0;
static const unsigned ranks[4]={0,3,2,1};
static const struct v8a_ram ram={landing.data,CAP,true};
static const struct v8x_grant grant={&ram,NULL,1,0,245781504,false};
#if CHANGING
static struct v8a_ram slots[64];
static unsigned offsets[64];
static const struct v8x_grant ready_table={slots,NULL,64,0,245781504,false};
#endif
static unsigned next_op,lookups,drains,downs;
static const struct v8x_op *owner;
typedef struct { unsigned copy,ready,enter,leave,release; } record;
static struct {
    unsigned prepare,bind,end,checks,witness;
    unsigned drain[4],halt[4],boundary[4];
    record op[64];
} runs[TIMED_CASES];
static bool paired(unsigned k) { return !DIRECT_CASE && (k==1 || k==2); }
static bool direct(unsigned k) { return DIRECT_CASE && (k==1 || k==2); }
static unsigned elapsed(void) { return tbpt_count()-start; }
static void emit(void)
{
    for (unsigned k=0;k<used;++k) {
        debugf("TBPT,RUN,k=%u,paired=%u,prepare=%u,bind=%u,end=%u,checks=%u,x=0x%08x\n",
               k,(unsigned)paired(k),runs[k].prepare,runs[k].bind,runs[k].end,runs[k].checks,runs[k].witness);
        for (unsigned j=0;j<64;++j) {
            record *r=&runs[k].op[j];
            unsigned rank=ranks[j/16];
            debugf("TBPT,OP,k=%u,j=%u,expert=%u,rank=%u,band=%u,copy=%u,ready=%u,enter=%u,leave=%u,release=%u\n",
                   k,j,route.expert[rank],rank,(unsigned)schedule[paired(k)][j%16],
                   r->copy,r->ready,r->enter,r->leave,r->release);
            if (j%16==15)
                debugf("TBPT,DRAIN,k=%u,batch=%u,begin=%u,halt=%u,down=%u\n",
                       k,j/16,runs[k].drain[j/16],runs[k].halt[j/16],runs[k].boundary[j/16]);
        }
    }
}
/* FINISH */
static bool lookup_cb(void *ctx,unsigned layer,enum v8a_role role,unsigned expert,
                      unsigned row,struct v8a_band *out)
{
    struct v8_band b;
    if (layer!=1 || role>V8A_UP || v8_lookup(layer,role==V8A_GATE?V8_GATE:V8_UP,expert,row,&b))
        return false;
    *out=(struct v8a_band){b.sector,b.padded_bytes,b.valid_bytes,b.payload_in_sector,b.cols,b.rows,b.format};
    ++lookups;
    return true;
}
static bool read_cb(void *ctx,const struct v8x_batch *batch,const struct v8x_op *op,const void **payload)
{
    if (next_op>=64 || owner || downs!=next_op/16 || lookups!=128) return false;
    unsigned rank=ranks[next_op/16],i=schedule[paired(used)][next_op%16];
    if (batch->count!=1 || batch->expert!=route.expert[rank] ||
        batch->consumers[0].rank!=rank || batch->consumers[0].tile ||
        op->role!=i/8 || op->row_start!=64*(i%8) ||
        op->ram!=(CHANGING && direct(used)?next_op:0) ||
        op->valid_bytes!=28416 || op->backing_bytes!=CAP) return false;
    record *r=&runs[used].op[next_op];
    r->copy=elapsed();
    if (!direct(used)) {
        memcpy(landing.data,resident[CHANGING?next_op:DIRECT_CASE?0:i],CAP);
        data_cache_hit_writeback(landing.data,CAP);
    }
    r->ready=elapsed();
    owner=op;
    *payload=CHANGING && direct(used)?resident[next_op]:landing.data;
    return true;
}
static bool project_cb(void *ctx,const struct v8x_batch *batch,const struct v8x_op *op,
                       unsigned index,const void *payload)
{
    if (op!=owner || index || next_op>=64 ||
        payload!=(CHANGING && direct(used)?resident[next_op]:landing.data)) return false;
    record *r=&runs[used].op[next_op];
    float *out=result_rows[batch->consumers[index].rank].y[op->role*8+op->row_start/64];
    r->enter=elapsed();
    bool ok=tb_pk_project(&sp,&gate_vector,payload,op->valid_bytes,64,out);
    r->leave=elapsed();
    return ok && !sp.failed &&
        (*SP_STATUS&(SP_STATUS_DMA_BUSY|SP_STATUS_DMA_FULL|SP_STATUS_HALTED))==SP_STATUS_HALTED;
}
static bool release_cb(void *ctx,const struct v8x_op *op)
{
    if (owner!=op || next_op>=64) return false;
    owner=NULL;
    runs[used].op[next_op++].release=elapsed();
    return true;
}
static bool drain_cb(void *ctx,const struct v8x_batch *batch)
{
    if (owner || drains>=4 || next_op!=16*(drains+1)) return false;
    runs[used].drain[drains]=elapsed();
    if (!tb_pk_drain(&sp) || sp.loaded || sp.failed) return false;
    runs[used].halt[drains++]=elapsed();
    return true;
}
static bool boundary_cb(void *ctx,const struct v8x_batch *batch)
{
    if (owner || downs>=4 || drains!=downs+1 || batch->down_after!=batch->drain_id ||
        batch->expert!=route.expert[ranks[downs]]) return false;
    runs[used].boundary[downs++]=elapsed();
    return true;
}
static const struct v8x_callbacks cb={lookup_cb,read_cb,project_cb,release_cb,drain_cb,boundary_cb};
static void setup(void)
{
    for (unsigned i=0;i<PACKETS;++i) {
        const uint8_t *packet=produce(DIRECT_CASE && !CHANGING?0:i);
        memcpy(resident[i],packet,28416);
#if CHANGING
        struct v8_band b;
        if (v8_lookup(1,i%16<8?V8_GATE:V8_UP,route.expert[ranks[i/16]],64*(i%8),&b)
            || b.padded_bytes!=CAP || b.valid_bytes!=28416 || b.payload_in_sector) finish_guest(1);
        slots[i]=(struct v8a_ram){resident[i],CAP,true};
        offsets[i]=b.sector*512;
        for (unsigned j=0;j<i;++j)
            if (offsets[j]==offsets[i] || !memcmp(resident[i],resident[j],28416)) finish_guest(1);
        data_cache_hit_writeback(resident[i],CAP);
#endif
        if (!i) memcpy(x,inputs,sizeof x);
        memcpy(inputs,x,sizeof x);
        reference(descriptor(i));
        memcpy(reference_rows[i],expected,256);
    }
}
static void trial(unsigned k)
{
    struct v8x_template order;
    memcpy(order.band,schedule[paired(k)],16);
    struct v8x_plan plan;
    memset(&landing,0xa5,sizeof landing);
    if (DIRECT_CASE && !CHANGING) {
        /* Both arms start with the same already coherent, exclusive slot. */
        memcpy(landing.data,resident[0],CAP);
        data_cache_hit_writeback(landing.data,CAP);
        data_cache_hit_writeback(resident[0],CAP);
    }
    memset(result_rows,0xa5,sizeof result_rows);
    next_op=lookups=drains=downs=0;
    if (owner || sp.loaded || (*PI_STATUS&7u) || timing_tuple()!=boot_tuple) finish_guest(1);
    unsigned epoch=sc64aux_pi_reset_count();
    start=tbpt_count();
    if (!tb_pk_prepare(&gate_vector,TB_PK_Q4,x,768)) finish_guest(1);
    runs[k].prepare=elapsed();
    const struct v8x_live live={&route,&position_id,1,1};
    if (v8x_bind_live(&plan,&storage,&order,&live,&grant,0,(struct v8x_first_ids){1,1,1,1},&cb,NULL)
        || plan.count!=4 || lookups!=64) finish_guest(1);
    const struct v8x_grant *published=&grant;
#if CHANGING
    for (unsigned b=0;b<4;++b) {
        if (plan.batches[b].expert!=route.expert[ranks[b]]) finish_guest(1);
        for (unsigned j=0;j<16;++j) {
            struct v8x_op *op=&storage.ops[b][j];
            unsigned slot=16*b+8*op->role+op->row_start/64;
            if (slot!=16*b+j || offsets[slot]!=op->image_offset) finish_guest(1);
            if (direct(k)) op->ram=slot;
        }
    }
    if (direct(k)) published=&ready_table;
#endif
    runs[k].bind=elapsed();
    if (v8x_execute(&plan,&live,published,&cb,NULL)) finish_guest(1);
    runs[k].end=elapsed();
    runs[k].checks=lookups;
    if (next_op!=64 || drains!=4 || downs!=4 || owner || sp.loaded || sp.failed ||
        (*PI_STATUS&7u) || timing_tuple()!=boot_tuple || sc64aux_pi_reset_count()!=epoch) finish_guest(1);
    for (unsigned t=0;t<4;++t) {
        for (unsigned i=0;i<N;++i) for (unsigned j=0;j<64;++j) {
            float v=result_rows[t].y[i][j];
            if (!isfinite(v) || bits(v)!=bits(reference_rows[CHANGING?16*ranks[t]+i:i][j])) finish_guest(1);
            runs[k].witness=runs[k].witness*33u+bits(v);
        }
        for (unsigned i=0;i<4;++i)
            if (result_rows[t].lo[i]!=0xa5a5a5a5u || result_rows[t].hi[i]!=0xa5a5a5a5u)
                finish_guest(1);
    }
    for (unsigned i=0;i<16;++i)
        if (landing.lo[i]!=0xa5a5a5a5u || landing.hi[i]!=0xa5a5a5a5u) finish_guest(1);
    ++used;
}
/* MAIN */
#endif
