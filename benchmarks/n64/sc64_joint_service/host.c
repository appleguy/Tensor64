/* Fake PI and synthetic SD data only. No timing from this harness is meaningful. */
#include <assert.h>
#include "plan.h"

static uint32_t dram, cart, len, status, ticks;
static unsigned polls, chunk, failure;
static uint32_t arena[(PI_SIZE + 2*PAD) / 4];
static uint32_t *const target = arena + PAD/4;
enum { TEST_DRAM = 0x120000 };

#define PI_DRAM_ADDR (&dram)
#define PI_CART_ADDR (&cart)
#define PI_WR_LEN (&len)
#define PI_STATUS (&status)
#define MEMORY_BARRIER() ((void)0)
#define TICKS_FROM_MS(ms) (ms)
static uint32_t count_read(void) { return ++ticks; }
static uint32_t host_status(void);
#include "train.h"

static uint32_t host_status(void)
{
    const unsigned off = completed * chunk;
    assert(cart == PI_CART + off && dram == TEST_DRAM + off && len + 1 == chunk);
    assert(cart / PAGE_BYTES == (cart + len) / PAGE_BYTES && off + chunk <= PI_SIZE);
    if (failure == 1) return 4;
    if (failure == 2) return 1;
    if ((polls++ % 3) < 2) return 1;
    for (unsigned i = off / 4; i < (off + chunk) / 4; ++i)
        target[i] = pattern(i);
    return 8;
}

static void test_plan(void)
{
    const uint32_t first = 0x7ffe0000;
    const uint32_t lba[] = {first + mixed_offsets[0], first + mixed_offsets[1]};
    uint32_t ring[4*MIX_JOBS];
    descriptors(ring, lba);
    assert(mixed_cart[0] > PI_CART - 0x10000000 + PI_SIZE + MIX_SECTOR);
    assert(mixed_cart[1] > mixed_cart[0] + MIX_BYTES + 2*MIX_SECTOR);
    assert(mixed_cart[1] + MIX_BYTES + MIX_SECTOR < 0x03800000);
    for (unsigned i = 0; i < MIX_JOBS; ++i) {
        const uint32_t *d = ring + 4*i;
        assert(d[0] == 0xff5 && d[2] == 131072);
        assert(d[1] == (i < 8 ? 0x02000000u : 0x02140000u) + (i % 8) * 131072);
        assert(d[3] == first + (i < 8 ? 4896 : 7344) + (i % 8) * 256);
        assert(d[3] + d[2]/512 <= first + 9792);
    }
    static uint8_t data[2][MIX_BYTES];
    uint8_t *oracles[2] = {data[0], data[1]};
    assert(poison_stripe(oracles) == 0);
    for (unsigned i = 0; i < MIX_SECTORS; ++i) {
        data[0][i*512] = (uint8_t)i;
        data[1][i*512] = (uint8_t)(i+1);
    }
    assert(poison_stripe(oracles) == 2); /* reject collision in window F */
}

static void test_train(void)
{
    unsigned total = 0;
    for (unsigned a = 0; a < CASES; ++a) {
        const arm *item = arms + a, *mirror = arms + CASES - a - 1;
        chunk = item->chunk;
        assert(chunk == mirror->chunk && item->jobs == mirror->jobs);
        assert((item->jobs == MIX_JOBS) == (item->name[0] != 'p'));
        assert(!!chunk == (item->name[0] != 's'));
        completed = polls = 0;
        ticks = UINT32_MAX - 14;
        pi_prefill(target);
        if (chunk) {
            assert(pi_train(TEST_DRAM, chunk) && status == 2);
            assert(completed * chunk == PI_SIZE && polls == completed * 3);
            assert(cart + len + 1 == 0x10480000 && dram + len + 1 == TEST_DRAM + PI_SIZE);
            for (unsigned i = 0; i < completed; ++i) {
                const pi_stamp *s = &stamps[i];
                assert(s->status == 1 && s->final == 8);
                assert(s->len_lo - s->launch_lo == 1 && s->launch_hi - s->len_lo == 1);
                assert(s->poll_lo - s->launch_hi == 1 && s->busy_lo - s->poll_lo == 1);
                assert(s->idle_hi - s->busy_lo == 2 && s->join_hi - s->idle_hi == 1);
                if (i) assert(s->launch_lo - stamps[i-1].join_hi == 1);
            }
            total += completed;
        }
        unsigned bad = 0, guard = 0;
        pi_check(target, !!chunk, &bad, &guard);
        assert(!bad && !guard);
        target[PI_SIZE/4-1] ^= 1;
        target[-1] ^= 1;
        target[PI_SIZE/4] ^= 1;
        pi_check(target, !!chunk, &bad, &guard);
        assert(bad == 1 && guard == 2);
    }
    assert(total == 1280);
    chunk = LONG_CHUNK;
    for (failure = 1; failure <= 2; ++failure) {
        completed = 0;
        ticks = UINT32_MAX - 10;
        assert(!pi_train(TEST_DRAM, chunk) && completed == 1 && status == 3);
        assert(stamps[0].final == (failure == 1 ? 4 : 1));
    }
}

int main(int argc, char **argv)
{
    test_plan();
    test_train();
    if (argc == 2) {
        FILE *out = fopen(argv[1], "wb");
        assert(out);
        for (unsigned i = 0; i < PI_SIZE/4; ++i) {
            const uint32_t v = pattern(i);
            const uint8_t b[] = {v >> 24, v >> 16, v >> 8, v};
            assert(fwrite(b, 1, sizeof b, out) == sizeof b);
        }
        assert(fclose(out) == 0);
    }
    puts("JOINT,HOST,cases=10,jobs=16,fragments=1280,poison=ok,guards=ok,wrap=ok,error=ok,timeout=ok");
}
