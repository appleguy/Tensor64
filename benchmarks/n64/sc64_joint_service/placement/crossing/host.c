#include <assert.h>
#include <stdio.h>
#include "plan.h"

static uint32_t clock_count, pi_dram, pi_cart, pi_len, pi_status;
static const uint32_t *responses;
static unsigned response_count, status_reads;
#define PI_DRAM_ADDR (&pi_dram)
#define PI_CART_ADDR (&pi_cart)
#define PI_WR_LEN (&pi_len)
#define PI_STATUS (&pi_status)
#define MEMORY_BARRIER() ((void)0)

static uint32_t count_read(void)
{
    return clock_count++;
}

static uint32_t host_status(void)
{
    const unsigned i = status_reads++;
    return responses[i < response_count ? i : response_count - 1];
}
#include "measure.h"

static uint32_t storage[(GUARD * 2 + MAX_BYTES) / 4];

static void poll_test(fragment f, const uint32_t *seq, unsigned n, unsigned budget,
                      bool good, bool idle, unsigned expected_reads)
{
    stamp s;
    clock_count = UINT32_MAX - 3;
    responses = seq;
    response_count = n;
    status_reads = 0;
    assert(measure(f, &s, budget) == good);
    assert(pi_dram == f.dram && pi_cart == f.cart && pi_len == f.bytes - 1);
    assert(pi_status == (good ? 2u : 3u));
    assert(status_reads == expected_reads);
    assert(s.idle == idle && s.status == seq[0]);
    assert(s.seen_busy == !!(seq[0] & 3u));
    assert(s.first_busy_lo == (s.seen_busy ? s.poll_lo : 0));
    assert(s.len_lo - s.launch_lo == 1 && s.launch_hi - s.len_lo == 1);
    assert(s.poll_lo - s.launch_hi == 1 && s.join_hi - s.status_hi == 1);
    assert(s.final == seq[status_reads <= n ? status_reads - 1 : n - 1]);
    if (s.seen_busy) {
        assert(s.last_busy_lo - s.poll_lo < s.status_hi - s.poll_lo);
        assert(s.last_busy_lo - s.poll_lo == status_reads - 1 - idle);
    } else {
        assert(s.last_busy_lo == 0);
    }
}

int main(void)
{
    static const unsigned widths[SHAPES] = {27648,27648,27648,18432,18432,26880,26880,27648,52224};
    static const unsigned lefts[SHAPES] = {20480,13312,6144,8192,10240,1280,24832,4096,4096};
    static const char order[] = "pcs spc cps scp";
    uint32_t *target = storage + GUARD/4;
    unsigned fragments = 0, words = 0;
    for (unsigned id = 0; id < CASES; ++id) {
        const plan p = make_plan(id);
        const unsigned pass = id / 27, shape_id = id / 3 % 9;
        const unsigned shape = pass < 2 ? shape_id : 8 - shape_id;
        assert(p.pass == pass && p.shape == shape && "pcs"[p.arm] == order[pass*4 + id%3]);
        assert(p.bytes == widths[shape] && p.left == lefts[shape]);
        assert(safe(p));
        assert(p.cart + p.left == p.seam - (p.arm == PLAIN ? 65536u : 0u));
        assert(p.seam == (pass == 0 || pass == 3 ? 0x10100000u : 0x10200000u));

        buffer(target, p, true);
        const check poisoned = buffer(target, p, false);
        assert(poisoned.bad == p.bytes/4 && !poisoned.before && !poisoned.after);
        unsigned written = 0;
        for (unsigned part = 0; part < p.fragments; ++part) {
            const fragment f = make_fragment(p, part);
            assert(f.cart == p.cart + written && f.dram == DRAM + written);
            assert(f.bytes && f.bytes <= p.bytes - written);
            assert((f.cart / PAGE != (f.cart + f.bytes - 1) / PAGE) == (p.arm == CROSS));
            for (unsigned off = 0; off < f.bytes; off += 4) {
                const uint64_t product = ((f.cart + off - ROM_START) / 4) * UINT64_C(0x9e3779b1);
                const uint32_t x = (product + 0x4a6f696e) % (UINT64_C(1) << 32);
                target[(written + off)/4] = x ^ (x / 65536);
            }
            written += f.bytes;
            ++fragments;
        }
        assert(written == p.bytes);
        const check clean = buffer(target, p, false);
        assert(!clean.bad && !clean.before && !clean.after);
        target[-1] ^= 1;
        target[p.left/4] ^= 1;
        target[p.bytes/4] ^= 1;
        const check corrupt = buffer(target, p, false);
        assert(corrupt.bad == 1 && corrupt.before == 1 && corrupt.after == 1);
        words += p.bytes/4;
    }
    const fragment f = make_fragment(make_plan(1), 0);
    poll_test(f, (uint32_t[]){8}, 1, 8, true, true, 1);
    poll_test(f, (uint32_t[]){1,3,2,8}, 4, 8, true, true, 4);
    poll_test(f, (uint32_t[]){1,4}, 2, 8, false, true, 2);
    poll_test(f, (uint32_t[]){1}, 1, 5, false, false, 4);
    printf("CROSS,HOST,cases=%u,fragments=%u,words=%u,guards=ok,wrap=ok,timeout=ok,error=ok,order=ok\n",
           CASES, fragments, words);
}
