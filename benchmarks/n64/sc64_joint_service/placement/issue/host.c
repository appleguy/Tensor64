#include <assert.h>
#include <stdio.h>
#include "plan.h"
#include "work.h"

typedef struct {
    uint32_t dram, cart;
    unsigned bytes, at;
} request;

static uint32_t clock_count;
static unsigned blocks, issued, joined, fail_join;
static bool busy;
static request req[2];
static uint32_t storage[(WIDTH+2*GUARD)/4];
static uint32_t *const target = storage + GUARD/4;
static uint32_t base;

static uint32_t count_read(void)
{
    return clock_count++;
}

static uint32_t work_block(uint32_t x)
{
    ++blocks;
    clock_count += 7168;
    return alu_block(x);
}

static void begin_pi(uint32_t dram, uint32_t cart, unsigned bytes)
{
    assert(!busy && issued < 2 && joined == issued);
    assert(dram >= base && dram-base+bytes <= WIDTH && rom_range(cart, bytes));
    req[issued++] = (request){dram, cart, bytes, blocks};
    busy = true;
}

static bool join_pi(uint32_t start)
{
    assert(busy && clock_count - start < 100000);
    clock_count += 11;
    const request r = req[joined++];
    busy = false;
    if (joined == fail_join)
        return false;
    for (unsigned i = 0; i < r.bytes; i += 4) {
        const uint32_t x = (uint32_t)(UINT64_C(0x4a6f696e) +
                           UINT64_C(0x9e3779b1)*((r.cart+i-ROM_START)/4));
        target[(r.dram-base+i)/4] = x ^ (x / 65536);
    }
    return true;
}
#include "window.h"

static sample simulate(plan p, unsigned failure)
{
    clock_count = UINT32_MAX - 3;
    blocks = issued = joined = 0;
    fail_join = failure;
    base = p.dram;
    const bool indexed = p.arm == TABLE;
    const uint32_t selector = indexed ? p.slot : p.cart0;
    return run_window(indexed, selector, p.first, p.dram, p.bytes0, p.cart1, p.bytes1);
}

int main(void)
{
    init_lut();
    for (unsigned i = 0; i < SLOTS; ++i) {
        assert((load_slot(i) == INVALID) == (i >= VALID));
        if (i < VALID) {
            assert(rom_range(load_slot(i), WIDTH));
            for (unsigned j = 0; j < i; ++j)
                assert(load_slot(i) != load_slot(j));
        }
    }
    unsigned words = 0, fragments = 0, skipped = 0;
    for (unsigned id = 0; id < CASES; ++id) {
        const plan p = make_plan(id);
        const unsigned group = id / ARMS;
        const bool reverse = group == 1 || group == 2;
        const unsigned order = reverse ? 14 - id%15 : id%15;
        const unsigned shape = (order+1)/2;
        static const enum arm arms[] = {
            ALU, DIRECT, TABLE, DIRECT, TABLE, DIRECT, TABLE,
            INLINE, SYNC, INLINE, SYNC, INLINE, SYNC, INLINE, SYNC,
        };
        static const unsigned left[] = {14336,1024,14848,1536};
        static const unsigned cuts[] = {4,1,4,1};
        assert(p.arm == arms[order] && p.shape == shape && p.pass == group && safe(p));
        if (shape >= 4)
            assert(p.bytes0 == left[shape-4] && p.first == (p.arm == INLINE ? cuts[shape-4] : 8));
        skipped += crosses(p.cart0, p.bytes0);
        for (unsigned rep = 0; rep < REPS; ++rep) {
            buffer(target, p, true);
            const check poison = buffer(target, p, false);
            assert(poison.words == poison.bad && !poison.before && !poison.after);
            const sample s = simulate(p, 0);
            assert(s.ok && s.digest == DIGEST && blocks == BLOCKS && !busy && issued == joined);
            assert(s.hi-s.lo == 1 + BLOCKS*7168 + 11*issued);
            assert(issued == (unsigned)(p.bytes0 != 0) + (p.bytes1 != 0));
            if (p.bytes0)
                assert(req[0].at == 0 && req[0].dram == p.dram &&
                       req[0].cart == p.cart0 && req[0].bytes == p.bytes0);
            if (p.bytes1)
                assert(req[1].at == p.first && req[1].dram == p.dram + p.bytes0 &&
                       req[1].cart == p.cart1 && req[1].bytes == p.bytes1);
            const check clean = buffer(target, p, false);
            assert(!clean.bad && !clean.before && !clean.after);
            words += clean.words;
            fragments += issued;
        }
        target[-1] ^= 1;
        target[(p.bytes0+p.bytes1)/4] ^= 1;
        const check corrupt = buffer(target, p, false);
        assert(corrupt.before == 1 && corrupt.after == 1);
    }
    plan p = make_plan(7);
    assert(!simulate(p, 1).ok && !busy && issued == 1 && joined == 1 && blocks == p.first);
    assert(!simulate(p, 2).ok && !busy && issued == 2 && joined == 2 && blocks == BLOCKS);
    p = make_plan(2);
    p.slot = VALID;
    assert(!simulate(p, 0).ok && !issued && !blocks);
    printf("ISSUE,HOST,cases=%u,samples=%u,skips=%u,fragments=%u,words=%u,"
           "digest=0x%08x,wrap=ok,guards=ok,join_error=ok,sentinel=ok\n",
           CASES, CASES*REPS, skipped, fragments, words, DIGEST);
}
