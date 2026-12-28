/* Exercise the actual train against register mocks, without an emulator or device. */
#include <assert.h>
#include "placement.h"

static uint32_t dram, cart, len, status, ticks;
static unsigned polls, reads, failure;
static uint32_t arena[(PI_SIZE + 2*PAD)/4];
static uint32_t *const target = arena + PAD/4;
static const arm *item;
static uint8_t visited[MAX_FRAGMENTS];

#define PI_DRAM_ADDR (&dram)
#define PI_CART_ADDR (&cart)
#define PI_WR_LEN (&len)
#define PI_STATUS (&status)
#define MEMORY_BARRIER() ((void)0)
#define TICKS_FROM_MS(ms) (ms)
static uint32_t count_read(void) { return ++ticks; }
static uint32_t current_line(void) { assert(status == 2 || status == 3); return ++reads; }
static uint32_t host_status(void);
#include "issue.h"

static uint32_t host_status(void)
{
    const unsigned bytes = item->chunk, pieces = PI_SIZE / bytes;
    const unsigned slot = item->mask ? (completed + pieces/2) % pieces : completed;
    assert(cart == PI_CART + completed * bytes && dram == PREFERRED + slot * bytes);
    assert(len + 1 == bytes && slot < pieces && !visited[slot]);
    if (failure == 1) return 4;
    if (failure == 2) return 1;
    if ((polls++ % 3) < 2) return 1;
    visited[slot] = 1;
    for (unsigned i = 0; i < bytes/4; ++i)
        target[(dram-PREFERRED)/4+i] = pattern((cart-PI_CART)/4+i);
    return 8;
}

int main(void)
{
    assert(choose_base(0x40000) == 0x58000 && choose_base(0x60000) == 0x60800);
    assert(phase_line('A',0x00920192,525) == 194 && phase_line('B',0x00920192,525) == 460);
    assert(!phase_line('A',0x01230120,525) && !phase_line('B',0x00920192,440));
    unsigned total = 0, seen = 0;
    for (unsigned a = 0; a < CASES; ++a) {
        item = &arms[a];
        const arm *mirror = &arms[CASES-1-a];
        assert(item->mask == mirror->mask && item->chunk == mirror->chunk && item->phase == mirror->phase);
        const unsigned key = (!!item->mask << 2) | ((item->chunk == LARGE) << 1) | (item->phase == 'B');
        seen |= 1u << key;
        ticks = UINT32_MAX - 17;
        completed = polls = reads = 0;
        memset(visited, 0, sizeof visited);
        poison(target, item->mask);
        assert(pi_train(PREFERRED, item->chunk, item->mask));
        assert(completed * item->chunk == PI_SIZE && reads == completed && polls == 3 * completed);
        for (unsigned i = 0; i < completed; ++i) {
            const pi_stamp *s = &stamps[i];
            assert(visited[i] && s->vi == i+1 && s->vi_hi - s->join_hi == 1);
            assert(s->status == 1 && s->final == 8 && s->busy_lo - s->poll_lo == 1);
            assert(s->idle_hi - s->busy_lo == 2 && s->join_hi - s->idle_hi == 1);
            assert(s->len_lo - s->launch_lo == 1 && s->launch_hi - s->len_lo == 1);
            if (i) assert(s->launch_lo - stamps[i-1].vi_hi == 1);
        }
        total += completed;
        unsigned bad = 0, guard = 0;
        check(target, item->mask, &bad, &guard);
        assert(!bad && !guard);
        target[-1] ^= 1;
        target[SWAP/4-1] ^= 1;
        target[SWAP/4] ^= 1;
        target[PI_SIZE/4] ^= 1;
        check(target, item->mask, &bad, &guard);
        assert(bad == 2 && guard == 2);
    }
    assert(total == 2560 && seen == 255);
    for (failure = 1; failure <= 2; ++failure) {
        completed = 0;
        visited[0] = 0;
        ticks = UINT32_MAX - 9;
        assert(!pi_train(PREFERRED, item->chunk, item->mask) && completed == 1 && status == 3);
    }
    puts("PLACE,HOST,cases=16,fragments=2560,phases=ok,seam=ok,guards=ok,wrap=ok,error=ok,timeout=ok");
}
