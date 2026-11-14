#include "probe.h"
#include <assert.h>
#include <stdio.h>
static l9_probe p;
int main(void) {
    unsigned i;
    assert(sizeof(p) + 128u * sizeof(uint64_t) == 46592);
    for (i = 0; i < 128; ++i) {
        unsigned before = p.main.used;
        l9_main_write(&p, L9_STAMP, i, 7, 9, 10, 11, 12);
        assert(p.main.used == before + (unsigned)l9_selected(i));
    }
    assert(p.main.used == 8 && (p.main.records[0].token_key >> 10) == 16);
    assert((p.main.records[7].token_key >> 10) == 115);
    assert(p.main.records[0].tick == 9 && p.main.records[0].irq_status == 12);
    l9_irq_write(&p, L9_NULL, 16, 3, 99, 10, 11, 12);
    assert(p.irq.used == 1 && p.irq.records[0].tick == 0 && (p.irq.records[0].token_key & 1023u) == 3);
    for (i = p.main.used; i < L9_MAIN_CAP + 2; ++i)
        l9_main_write(&p, L9_STAMP, 17, 1, i, 0, 0, 0);
    assert(p.main.used == L9_MAIN_CAP && p.main.lost == 2);
    assert(p.irq.used == 1 && p.irq.lost == 0);
    p.main.lost = UINT32_MAX;
    l9_main_write(&p, L9_STAMP, 17, 1, 0, 0, 0, 0);
    assert(p.main.lost == UINT32_MAX);
    puts("probe tests passed");
}
