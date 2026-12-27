/* Host test of the actual policy and the historical slots_at/slots_for pair.
 * oracle.py injects only those declarations and the original allocation map. */
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#define N1_TOKEN
#include "n1.h"

#define X_CAP 62
#define X_SECT 0
#define debugf printf
#define wait_ms(n) ((void)0)
static char placement_arm;
static void n1_read(void *d, uint32_t o, uint32_t n) { abort(); }
static void n1_row(uint8_t *d, uint32_t r) { abort(); }
/* HISTORICAL_LAYOUT */
#include "slots.h"

static uint8_t arena[62 * SLOT + 16] __attribute__((aligned(16)));
static n1_kvb cache[N1_WIN / 16 * N1_KVN];
static int bytes, writes;
static uint8_t packet[1027];

void __real_usb_write(int datatype, const void *data, int size) {
    assert(datatype == 1 && (const uint8_t *)data == packet + bytes);
    assert(size > 0 && ((size+1)&~1) <= 512);
    bytes += size;
    writes++;
}

static void arm(uint32_t tag, int base) {
    memset(slot, 0, sizeof(slot));
    kvm = cache;
    uint8_t *q = arena;
    nslot = ALLOCATED;
    /* HISTORICAL_MAP */
    nbase = nslot;
    slots_for(N1_WIN);
    placement_arm = select_slots(tag);
    assert(placement_arm == (char)(tag>>24) && eligible == base);
    assert(apply_slot_policy());
    assert(nbase == base && nslot == base);
    report_slots();
    for (int p = 0; p < N1_WIN; ++p) {
        slots_for(p);
        int borrow = (KVB - 16 - (p/16+1) * 0x24000) / 41312;
        assert(nslot == base + borrow && nslot <= NSLOT);
        assert(from[0] == 0 && from[5] <= nslot - 12);
        for (int i = 0; i < 5; ++i) assert(from[i] < from[i + 1]);
        for (int j = 0; j < nslot; ++j) {
            if (j < base) {
                assert(slot[j].p == arena + 16 + j * SLOT);
            } else {
                int off = KVB - (j-base+1) * SLOT;
                assert(slot[j].p == (uint8_t *)cache + off);
                assert(off - 16 >= (p/16+1) * 0x24000);
                assert(j * SLOT >= D_END);
            }
        }
    }
}

int main(void) {
    arm(0x50303632, 62);
    arm(0x50303630, 60);
    arm(0x57303632, 62);
    arm(0x57303630, 60);
    assert(select_slots(0) == 0 && select_slots(0x50303631) == 0);
    nbase = nslot = 61;
    assert(!apply_slot_policy());
    for (int n = 0; n <= (int)sizeof packet; ++n) {
        bytes = writes = 0;
        __wrap_usb_write(1, packet, n);
        assert(bytes == n && writes == (n+511)/512);
    }
    printf("LAYOUT,arms=4,positions=128,packets=1028,errors=0\n");
}
