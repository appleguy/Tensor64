/* Interpose only the callback registered by the status display_init. The SDK
 * handler would reselect the smaller HUD surface even in wide mode. */
enum { NARROW = 0x00920192, WIDE = 0x002501ff };
static struct {
    uint32_t saved;
    volatile uint32_t request, installed;
} scan;
typedef void (*vi_callback)(void);
static vi_callback stock;

static bool mode_ok(uint32_t origin, bool wide)
{
    return READ_VI(0) == 0x3202 && READ_VI(1) == origin &&
           READ_VI(2) == (wide ? 640u : 320u) && READ_VI(6) == 525 &&
           READ_VI(10) == (wide ? WIDE : NARROW) &&
           READ_VI(12) == (wide ? 1024u : 512u) && READ_VI(13) == 1024;
}

static void select_frame(uint32_t next)
{
    if (!next || !scan.installed) {
        READ_VI(2) = next ? 640 : 320;
        READ_VI(10) = next ? WIDE : NARROW;
        READ_VI(12) = next ? 1024 : 512;
    }
    READ_VI(1) = next ? next : scan.saved;
    MEMORY_BARRIER();
    scan.installed = next;
}

static void wide_vblank(void)
{
    if (!scan.request && !scan.installed) {
        stock();
        return;
    }
    uint32_t line = current_line();
    if (line >= 37 && line < 511)
        return;
    select_frame(scan.request);
}

#ifdef __mips__
static volatile bool capturing;
void __real_register_VI_handler(vi_callback fn);
void __real_unregister_VI_handler(vi_callback fn);

void __wrap_register_VI_handler(vi_callback fn)
{
    if (capturing && !stock) {
        stock = fn;
        __real_register_VI_handler(wide_vblank);
    } else {
        __real_register_VI_handler(fn);
    }
}

void __wrap_unregister_VI_handler(vi_callback fn)
{
    if (stock && fn == stock) {
        __real_unregister_VI_handler(wide_vblank);
        stock = NULL;
    } else {
        __real_unregister_VI_handler(fn);
    }
}

static bool switch_to(uint32_t next)
{
    uint32_t start = count_read();
    scan.request = next;
    while (scan.installed != next)
        if (count_read() - start >= TICKS_FROM_MS(100))
            return false;
    return mode_ok(next ? next : scan.saved, next != 0);
}

static void wide_recover(void)
{
    scan.request = 0;
    if (scan.saved && (READ_VI(0) & 3)) {
        uint32_t start = count_read();
        do {
            uint32_t line = current_line();
            if (line < 37 || line >= 511) {
                select_frame(0);
                break;
            }
        } while (count_read() - start < TICKS_FROM_MS(50));
    }
    pipe_profile_recover();
}

static bool restore_status(void)
{
    if (!scan.saved)
        return true;
    bool restored = switch_to(0);
    if (!restored)
        wide_recover();
    return restored && mode_ok(scan.saved, false);
}
#endif
