/* Host-only negative cases for the probe's final observation. */
#include <stdint.h>
#include <stdbool.h>
#include <assert.h>
#include <stdio.h>

#define PI_STATUS (&status)
enum { PIPE_C_FAST = 0x1fff0040 };
static uint32_t status, tuple, profile_boot = 0x03071240, word;
static bool profile_arming, cleanup_blocked;
static int reopen;
static unsigned pio;
static uint32_t t64_pi_read(void) { return tuple; }
static bool profile_cart_read(uint32_t address, uint32_t *out)
{
    assert(address == PIPE_C_FAST);
    if (tuple != profile_boot || (status & 7)) return false;
    ++pio;
    *out = word;
    return true;
}
#include "observe.inc"

int main(void)
{
    tuple = profile_boot;
    word = 0x5b000003;
    status = 8;
    snapshot(&before_close);
    snapshot(&after_exit);
    assert(!pio);
    for (unsigned i = 0; i < 128; ++i) {
        sampled = false;
        value = 0;
        pio = 0;
        tuple = profile_boot ^ (i & 1);
        status = 8 | ((i >> 1) & 3);
        profile_arming = (i & 8) != 0;
        cleanup_blocked = (i & 16) != 0;
        reopen = i & 32 ? -1 : 0;
        word = i & 64 ? 0x5b060002 : 0x5b000003;
        assert(observe_reopen() == (i == 0));
        assert(post.tuple == tuple && post.pi == status && post.armed == profile_arming);
        assert(pio == ((i & 63) == 0));
        assert(value == (pio ? word : 0));
        assert(pi_after == status);
    }
    status = 4;
    tuple = profile_boot;
    cleanup_blocked = profile_arming = false;
    reopen = 0;
    word = 0x5b000000;
    assert(!observe_reopen() && pi_after == 4);
    puts("TBFC host observer passed 128 combinations and sticky PI error");
}
