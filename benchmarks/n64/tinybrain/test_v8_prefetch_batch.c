/* cc -std=c11 test_v8_prefetch_batch.c v8_live_bind.c v8_executor.c v8_prefetch.c v8_async_transport.c */
#include "v8_prefetch_batch.h"
#include "v8_live_bind.h"
#ifdef NDEBUG
#error "This test requires assertions"
#endif
#include <assert.h>
#include <stdio.h>
#include <string.h>

enum { PAD = 28672, VALID = 28416, SECTORS = PAD / 512 };
static _Alignas(16) unsigned char landing[2][PAD];
static unsigned tag[2], reads, copies, uses, drains, downs;
static struct v8a_transport io;
static struct v8p pump;
static struct v8p_request requests[V8X_BANDS];
static struct v8p_use use;
static const struct v8a_route routes[] = {{1,{0,1,2,3}}, {1,{3,2,1,0}}};
static const uint32_t ids[] = {2,7};
static const struct v8x_live live = {routes, ids, 2, 1};
static const struct v8a_cart cart[] = {{0,PAD},{PAD,PAD}};
static const struct v8a_ram ram[] = {{landing[0],PAD,true},{landing[1],PAD,true}};
static const struct v8x_grant grant = {ram,cart,2,2,64*PAD,true};

static bool lookup(void *ctx, unsigned layer, enum v8a_role role, unsigned expert,
                   unsigned row, struct v8a_band *b)
{
    (void)ctx;
    assert(layer == 1 && expert < 4 && role <= V8A_UP && row < 512);
    *b = (struct v8a_band){(expert*16 + role*8 + row/64)*SECTORS,
                          PAD,VALID,0,768,64,1};
    return true;
}
static bool sd(void *ctx, uint32_t sector, uint32_t count, uint32_t addr)
{
    (void)ctx;
    assert(count == SECTORS && sector % SECTORS == 0 && addr/PAD < 2);
    tag[addr/PAD] = sector/SECTORS + 1;
    ++reads;
    return true;
}
static enum v8a_poll done(void *ctx) { (void)ctx; return V8A_DONE; }
static bool pi(void *ctx, uint32_t addr, void *dst, uint32_t size)
{
    (void)ctx;
    assert(size == VALID && addr/PAD < 2);
    memset(dst, tag[addr/PAD], size);
    ++copies;
    return true;
}
static bool prepare(void *ctx, void *dst, uint32_t n, const struct v8a_band *b, bool full)
{
    (void)ctx; (void)full;
    assert(n == PAD && b->valid == VALID);
    ((unsigned char *)dst)[VALID] = 0xaf;
    return true;
}
static const struct v8a_ops ops = {
    .lookup=lookup, .sd_issue=sd, .sd_poll=done,
    .pi_issue=pi, .pi_poll=done, .prepare=prepare
};

/* The synchronous executor opens just the next edge, even with two slots. */
static bool acquire(void *ctx, const struct v8x_batch *batch, const struct v8x_op *op,
                    const void **payload)
{
    (void)ctx;
    if (op == batch->ops)
        assert(v8p_bind_batch(&pump,&io,&live,batch,requests));
    unsigned end = pump.used + 1;
    struct v8p_report report;
    for (unsigned i=0; i<8; i++) {
        assert(v8p_pump(&pump,(struct v8p_ready){end,end,end,3},&report));
        if (!report.use.payload) continue;
        use = report.use;
        *payload = use.payload;
        return use.first && use.action.op_id == op->op_id;
    }
    return false;
}
static bool project(void *ctx, const struct v8x_batch *batch, const struct v8x_op *op,
                    unsigned i, const void *payload)
{
    (void)ctx;
    if (i) {
        struct v8p_report report;
        unsigned end = pump.used + 1;
        assert(v8p_pump(&pump,(struct v8p_ready){end,end,end,3},&report));
        use = report.use;
    }
    assert(use.payload == payload && use.position == i && use.last == (i == 1));
    assert(use.rank == batch->consumers[i].rank && use.action.op_id == op->op_id);
    const unsigned char *bytes = payload;
    assert(bytes[0] == op->image_offset/PAD + 1 && bytes[VALID] == 0xaf);
    ++uses;
    if (i) return true;
    assert(v8p_finish(&pump,&use) && !v8p_finish(&pump,&use));
    return io.rs[op->ram].state == V8A_HELD;
}
static bool release(void *ctx, const struct v8x_op *op)
{
    (void)ctx;
    return v8p_finish(&pump,&use) && io.rs[op->ram].state == V8A_FREE;
}
static bool drain(void *ctx, const struct v8x_batch *batch)
{
    (void)ctx; (void)batch;
    ++drains;
    return pump.used == 16 && io.pi < 0 && io.sd < 0;
}
static bool down(void *ctx, const struct v8x_batch *batch)
{
    (void)ctx;
    ++downs;
    return downs == drains && downs == batch->expert+1u;
}

int main(void)
{
    const struct v8x_callbacks cb = {lookup,acquire,project,release,drain,down};
    struct v8x_batch batch[4];
    struct v8x_consumer consumer[4][2];
    struct v8x_op bands[4][16];
    unsigned prev = 1;
    for (unsigned e=0; e<4; e++) {
        consumer[e][0] = (struct v8x_consumer){ids[0],0,e};
        consumer[e][1] = (struct v8x_consumer){ids[1],1,3-e};
        for (unsigned j=0; j<16; j++) {
            unsigned id = prev+1, k = e*16+j+1;
            unsigned role = j%2, row = j/2;
            bands[e][j] = (struct v8x_op){id,k,k,k,2*k-1,prev,
                (e*16+role*8+row)*PAD,VALID,PAD,64*row,role,j%2,j%2};
            prev = id;
        }
        batch[e] = (struct v8x_batch){consumer[e],bands[e],prev,prev+1,prev+1,prev+2,e,2};
        prev += 2;
    }
    const struct v8x_plan plan = {batch,1,prev,1,2,4};
    /* Carry only the solver's permutation into a different live routing.
       The serial binder must rebuild membership, IDs and extents. */
    static struct v8x_storage storage;
    struct v8x_template order;
    struct v8x_plan bound;
    const struct v8x_first_ids first = {1,1,1,1};
    const struct v8x_grant serial = {ram,NULL,1,0,64*PAD,false};
    const struct v8a_route changed[] = {{1,{3,0,2,1}}, {1,{1,2,3,0}}};
    const struct v8x_live now = {changed,ids,2,17};
    assert(v8x_extract_template(&plan,&order) == V8X_OK);
    assert(v8x_bind_live(&bound,&storage,&order,&now,&grant,0,first,&cb,NULL) == V8X_GRANT);
    assert(v8x_bind_live(&bound,&storage,&order,&now,&serial,0,first,&cb,NULL) == V8X_OK);
    assert(v8x_validate(&bound,&now,&serial,&cb,NULL) == V8X_OK);
    assert(bound.batches[0].consumers[0].rank == 1 && bound.batches[0].consumers[1].rank == 3);
    assert(bound.batches[0].ops[1].role == V8A_UP && bound.batches[0].ops[1].request_id == 9);
    assert(bound.batches[0].ops[1].image_offset == 8*PAD && reads == 0);
    const struct v8x_live stale = {routes,ids,2,17};
    assert(v8x_execute(&bound,&stale,&serial,&cb,NULL) == V8X_ROUTE && reads == 0);

    assert(v8a_init(&io,&ops,NULL,64*SECTORS,cart,2,ram,2));
    consumer[3][1].rank = 1;
    assert(v8x_execute(&plan,&live,&grant,&cb,NULL) == V8X_ROUTE && reads == 0);
    consumer[3][1].rank = 0;
    assert(v8x_execute(&plan,&live,&grant,&cb,NULL) == V8X_OK);
    assert(reads == 64 && copies == 64 && uses == 128 && downs == 4);

    /* Separate fixture with every SD/PI edge open. Hold one consumer while
       the next transfer completes. The third must not reuse its landing. */
    assert(v8p_bind_batch(&pump,&io,&live,batch,requests));
    struct v8p_report r;
    const struct v8p_ready all = {16,16,16,3};
    struct v8p_use held = {0};
    for (unsigned i=0; i<12; i++) {
        assert(v8p_pump(&pump,all,&r));
        if (r.use.payload) held = r.use;
    }
    assert(pump.outstanding && pump.copied == 2 && pump.used == 0);
    assert(io.rs[0].state == V8A_HELD && io.rs[1].state == V8A_COMPLETE);
    assert(landing[0][0] == 1 && landing[1][0] == 9);
    assert(v8p_finish(&pump,&held) && io.rs[0].state == V8A_HELD);
    assert(v8p_pump(&pump,all,&r) && r.use.last && r.use.payload == held.payload);
    assert(!v8p_finish(&pump,&held) && v8p_finish(&pump,&r.use));
    assert(io.rs[0].state == V8A_FREE);
    assert(v8p_abort(&pump,true) == V8A_READY);
    puts("64 bands, 128 uses, 4 native-down callbacks and delayed release passed");
}
/* tensor64-lead · GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79 */
