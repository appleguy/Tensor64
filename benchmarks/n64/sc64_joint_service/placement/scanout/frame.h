/* Keep all pixels and both sets of guards inside live allocations. */
enum {
    SCAN_BASE = 0x480000, SCAN_BYTES = 320*128*2,
    SCAN_END = SCAN_BASE + SCAN_BYTES,
    SCAN_AREA = PI_SIZE + 2*PAD + EXTRA,
    ACTIVE_START = 146, ACTIVE_END = 402
};
_Static_assert(PREFERRED + PI_SIZE + PAD <= SCAN_BASE - PAD &&
               SCAN_END + PAD <= 0x500000, "PI and VI guards must be disjoint");

static bool valid_arena(uint32_t base, uint32_t bytes, uint32_t original)
{
    return (base & (PAD-1)) == 0 && base + PAD <= PREFERRED &&
           base + SCAN_AREA <= bytes && SCAN_END + PAD <= base + SCAN_AREA &&
           original && original < base && original + SCAN_BYTES <= base;
}

static void init_screen(uint8_t *high, const uint8_t *original)
{
    memset(high - PAD, 0x6c, PAD);
    memcpy(high, original, SCAN_BYTES);
    memset(high + SCAN_BYTES, 0xc6, PAD);
}

static unsigned screen_guards(const uint8_t *high)
{
    unsigned bad = 0;
    for (int i = 0; i < PAD; ++i) {
        bad += high[i-PAD] != 0x6c;
        bad += high[i+SCAN_BYTES] != 0xc6;
    }
    return bad;
}

#ifdef __mips__
static uint8_t *high;
static struct {
    uint32_t saved;
    volatile uint32_t request, installed, late;
} scan;

/* The SDK prepends callbacks. Register before display_init so this runs
 * immediately AFTER the stock single-buffer callback at VI interrupt 2.
 * Both buffers remain live throughout. During setup and on return we leave
 * the stock callback wholly in control. */
static void scan_vblank(void)
{
    if (!scan.request && !scan.installed)
        return;
    const uint32_t line = current_line();
    if (line >= ACTIVE_START && line < ACTIVE_END) {
        scan.late = 1;
        return;
    }
    const uint32_t next = scan.request ? SCAN_BASE : scan.saved;
    READ_VI(1) = next;
    MEMORY_BARRIER();
    scan.installed = scan.request;
}

static bool switch_at_blank(bool on)
{
    uint32_t start = count_read();
    scan.request = on;
    while (scan.installed != on) {
        if (count_read() - start >= TICKS_FROM_MS(100))
            return false;
    }
    return READ_VI(1) == (on ? SCAN_BASE : scan.saved);
}

static void scan_recover(void)
{
    /* IRQ callbacks may not run during a crash. AUX already disables VI
     * before its recovery hook. Keep both framebuffers alive in either case. */
    scan.request = 0;
    if (scan.saved && (READ_VI(0) & 3)) {
        uint32_t start = count_read();
        do {
            uint32_t line = current_line();
            if (line < ACTIVE_START || line >= ACTIVE_END) {
                READ_VI(1) = scan.saved;
                MEMORY_BARRIER();
                scan.installed = 0;
                break;
            }
        } while (count_read() - start < TICKS_FROM_MS(50));
    }
    pipe_profile_recover();
}

static const char *scan_start(uint8_t *arena, uint32_t base)
{
    const uint32_t original = READ_VI(1);
    if (destination != PREFERRED || !valid_arena(base, get_memory_size(), original))
        return "scanout_bounds";
    if (READ_VI(0) != 0x3202 || READ_VI(2) != 320 || READ_VI(6) != 525 ||
        READ_VI(10) != 0x00920192 || READ_VI(12) != 512 || READ_VI(13) != 1024)
        return "scanout_mode";
    high = arena + (SCAN_BASE - base);
    const uint8_t *source = (const uint8_t *)(uintptr_t)(0xa0000000u | original);
    init_screen(high, source);
    MEMORY_BARRIER();
    if (screen_guards(high) || memcmp(high, source, SCAN_BYTES))
        return "scanout_pixels";
    scan.saved = original;
    t64_crash_recovery_set_pre_crash_hook(scan_recover);
    sc64aux_set_reboot_hook(scan_recover);
    if (!switch_at_blank(true) || scan.late)
        return "scanout_switch";
    return NULL;
}

static bool scan_finish(void)
{
    if (!scan.saved)
        return true;
    bool restored = switch_at_blank(false);
    if (!restored)
        scan_recover();
    return restored && READ_VI(1) == scan.saved && !scan.late &&
           !screen_guards(high) &&
           !memcmp(high, (const void *)(uintptr_t)(0xa0000000u | scan.saved), SCAN_BYTES);
}
#endif
