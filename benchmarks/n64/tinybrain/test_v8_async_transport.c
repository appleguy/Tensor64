#include <assert.h>
#include "v8_async_transport.h"
#include "v8_lookup_generated.h"

struct mock {
    bool sd, pi, fail_start, short_sd, uncertain_pi;
    unsigned sd_count, pi_bytes, full, selective;
    uint32_t sector;
};

static bool lookup(void *ctx, unsigned layer, enum v8a_role role, unsigned expert,
                   unsigned row, struct v8a_band *out)
{
    (void)ctx;
    const enum v8_role roles[] = {V8_GATE, V8_UP, V8_DOWN};
    struct v8_band b;
    if (v8_lookup(layer, roles[role], expert, row, &b)) return false;
    *out = (struct v8a_band){b.sector, b.padded_bytes, b.valid_bytes,
                            b.payload_in_sector, b.cols, b.rows, b.format};
    return true;
}

static bool sd_issue(void *ctx, uint32_t sector, uint32_t count, uint32_t cart)
{
    struct mock *m = ctx;
    assert(!m->sd && !m->pi && (cart == 0x10000000 || cart == 0x10010000));
    m->sd = true;
    m->sd_count = count;
    m->sector = sector;
    return !m->fail_start;
}

static enum v8a_poll sd_poll(void *ctx)
{
    struct mock *m = ctx;
    assert(m->sd && !m->pi);
    m->sd = false;
    return m->short_sd ? V8A_FAILED_IDLE : V8A_DONE;
}

static bool pi_issue(void *ctx, uint32_t cart, void *ram, uint32_t bytes)
{
    struct mock *m = ctx;
    assert(!m->pi && ram && (cart == 0x10000000 || cart == 0x10010000));
    m->pi = true;
    m->pi_bytes = bytes;
    return true;
}

static enum v8a_poll pi_poll(void *ctx)
{
    struct mock *m = ctx;
    assert(m->pi);
    if (m->uncertain_pi) return V8A_UNCERTAIN;
    m->pi = false;
    return V8A_DONE;
}

static bool prepare(void *ctx, void *ram, uint32_t capacity,
                    const struct v8a_band *band, bool full)
{
    struct mock *m = ctx;
    assert(ram && capacity == 32768 && band->valid == 28416);
    if (full) ++m->full;
    else ++m->selective;
    return true;
}

int main(void)
{
    static _Alignas(16) uint8_t buffers[2][32768];
    const struct v8a_cart pages[] = {{0x10000000, 32768}, {0x10010000, 32768}};
    const struct v8a_ram landings[] = {{buffers[0], 32768, true}, {buffers[1], 32768, true}};
    struct v8a_ops ops = {lookup, sd_issue, sd_poll, pi_issue, pi_poll, prepare, true};
    const struct v8a_route live = {2, {23, 19, 8, 1}};
    const struct v8a_step gate = {V8A_GATE, 1, 0}, up = {V8A_UP, 1, 0};
    struct v8a_ticket cg, cu, rg, ru;
    struct v8a_band band;
    struct v8_band expected;
    const void *payload;
    struct v8a_transport t;
    struct mock m = {0};

    assert(!v8_lookup(2,V8_GATE,19,0,&expected));
    assert(!v8_raw_lookup(2,V8_ROUTER,&expected));
    uint32_t tile;
    unsigned lane;
    assert(!v8_embedding(31999,2,&expected,&tile,&lane));
    assert(!v8_lookup(2,V8_GATE,19,0,&expected));
    assert(v8a_init(&t,&ops,&m,245781504/512,pages,2,landings,2));
    assert(v8a_issue_sd(&t,&live,gate,0,&cg) == V8A_READY);
    assert(m.sd_count == 56 && m.sector == expected.sector);
    assert(v8a_issue_pi(&t,cg,0,&rg) == V8A_WAIT);
    assert(v8a_progress(&t) == V8A_READY);
    assert(v8a_issue_sd(&t,&live,up,1,&cu) == V8A_READY);
    assert(v8a_issue_pi(&t,cg,0,&rg) == V8A_READY);
    assert(m.sd && m.pi && m.pi_bytes == 28416 && m.full == 1);
    assert(v8a_join(&t,rg,&payload,&band) == V8A_WAIT && !payload);
    assert(v8a_progress(&t) == V8A_READY);
    assert(v8a_join(&t,rg,&payload,&band) == V8A_READY && payload == buffers[0]);
    assert(v8a_issue_pi(&t,cu,0,&ru) == V8A_WAIT);
    assert(v8a_release(&t,rg));
    assert(v8a_issue_pi(&t,cu,0,&ru) == V8A_READY && m.selective == 1);
    assert(!v8a_release(&t,rg));
    assert(v8a_progress(&t) == V8A_READY);
    assert(v8a_join(&t,ru,&payload,&band) == V8A_READY);
    assert(v8a_release(&t,ru) && v8a_forget_ram(&t,0));

    assert(v8a_issue_sd(&t,&live,gate,0,&cg) == V8A_READY);
    assert(v8a_progress(&t) == V8A_READY);
    assert(v8a_issue_sd(&t,&live,up,1,&cu) == V8A_READY);
    assert(v8a_issue_pi(&t,cg,0,&rg) == V8A_READY && m.full == 2);
    m.uncertain_pi = true;
    assert(v8a_progress(&t) == V8A_ERROR);
    assert(v8a_drain(&t) == V8A_WAIT && m.sd && m.pi);
    assert(v8a_join(&t,rg,&payload,&band) == V8A_ERROR && !payload);
    m.uncertain_pi = false;
    assert(v8a_drain(&t) == V8A_READY && !m.sd && !m.pi);

    assert(v8a_init(&t,&ops,&m,245781504/512,pages,2,landings,2));
    m.short_sd = true;
    assert(v8a_issue_sd(&t,&live,gate,0,&cg) == V8A_READY);
    assert(v8a_progress(&t) == V8A_ERROR);
    assert(v8a_issue_pi(&t,cg,0,&rg) == V8A_ERROR);
    assert(v8a_drain(&t) == V8A_READY);

    assert(v8a_init(&t,&ops,&m,245781504/512,pages,2,landings,2));
    m.fail_start = true;
    assert(v8a_issue_sd(&t,&live,gate,0,&cg) == V8A_ERROR && m.sd);
    assert(v8a_drain(&t) == V8A_READY && !m.sd);

    ops.pi_during_sd = false;
    m = (struct mock){0};
    assert(v8a_init(&t,&ops,&m,245781504/512,pages,2,landings,2));
    assert(v8a_issue_sd(&t,&live,gate,0,&cg) == V8A_READY);
    assert(v8a_progress(&t) == V8A_READY);
    assert(v8a_issue_sd(&t,&live,up,1,&cu) == V8A_READY);
    assert(v8a_issue_pi(&t,cg,0,&rg) == V8A_WAIT && !m.pi && !m.full);
    assert(v8a_progress(&t) == V8A_READY);
    assert(v8a_issue_pi(&t,cg,0,&rg) == V8A_READY && m.pi && !m.sd);
    assert(v8a_drain(&t) == V8A_READY);
    return 0;
}
/* Author · codex-01a2bfbb-732b-7bc3-84a3-044559a411e2 · GPT-6.2 Sol · trial-dlq.12.45.24 */
