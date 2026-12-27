/* Included after the December 25 placement decoder. Only boot-time policy
 * changes. The original queue, dense barriers, and slots_for() own each step. */
enum { ALLOCATED = 62 };
_Static_assert(SLOT == 41312 && KVB == 0x120000 && NSLOT == 96, "N1 geometry");
_Static_assert(D_END <= 60 * SLOT && AHEAD == 16 && X_CAP == 62 && X_SECT == 0,
               "unexpected N1 placement or prefetch flags");

static int eligible;
static char select_slots(uint32_t tag) {
    switch (tag) {
        case 0x50303632: eligible = 62; return 'P';  /* P062 */
        case 0x50303630: eligible = 60; return 'P';
        case 0x57303632: eligible = 62; return 'W';
        case 0x57303630: eligible = 60; return 'W';
        default: return 0;
    }
}

/* Every call starts at 0x13800000. Keep even a long text write inside
 * the first 512 B of the two remapped experts. The SDK heartbeat is 4 B. */
void __real_usb_write(int datatype, const void *data, int size);
void __wrap_usb_write(int datatype, const void *data, int size) {
    const uint8_t *src = data;
    while (size > 512) {
        __real_usb_write(datatype, src, 512);
        src += 512;
        size -= 512;
    }
    if (size > 0) __real_usb_write(datatype, src, size);
}

static int apply_slot_policy(void) {
    if ((eligible != 60 && eligible != 62) || nbase != ALLOCATED ||
        nslot != ALLOCATED || slots_at(0) > NSLOT) return 0;
    for (int i = 0; i < ALLOCATED; ++i)
        if (slot[i].p != area + i * SLOT) return 0;
    /* Save no new allocation. Forward traversal is safe for the left shift.
     * For indices 60/61 in a 60 arm, use the original two highest KV slices.
     * The physical tail of the dense arena stays allocated and ineligible. */
    int borrowed = slots_at(0) - ALLOCATED;
    for (int j = 0; j < borrowed; ++j)
        slot[eligible + j].p = slot[ALLOCATED + j].p;
    nbase = eligible;
    slots_for(N1_WIN);
    if (nslot != eligible || from[5] > nslot - 12) return 0;
    uint8_t *top = (uint8_t *)kvm + KVB;
    for (int j = 0; j < borrowed; ++j)
        if (slot[eligible + j].p != top - (j + 1) * SLOT) return 0;
    return 1;
}

static void report_slots(void) {
    debugf("SLOTS,test=N1_DISPLAY_SLOTS,arm=%c%03d,allocated=62,eligible=%d,"
           "stride=41312,pi=40/0/15/0,extra_sd=0\n", placement_arm, eligible, eligible);
    wait_ms(20);
    for (int p = 0; p < 64; p += 16) {
        int n = slots_at(p);
        debugf("SLOT_MAP,pos=%d,active=%d,borrowed=%d,first=%08lx,lo=%08lx,hi=%08lx\n",
               p, n, n - nbase, (unsigned long)(uintptr_t)slot[nbase].p,
               (unsigned long)(uintptr_t)slot[n-1].p,
               (unsigned long)(uintptr_t)(slot[nbase].p + SLOT));
        wait_ms(20);
    }
}
