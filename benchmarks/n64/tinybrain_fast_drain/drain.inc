/* The final SC64 lock store is posted. No PI timing write may follow it
 * until the PI is idle. Keep the first read adjacent to real io_write. */
struct drain_record {
    uint32_t first, last, reads;
    unsigned keys;
};
static struct drain_record drain;
static bool exit_scope, saved_cart_irq;
void __real_io_write(uint32_t, uint32_t);

#ifndef DRAIN_HOST
/* The cart may still be locked. RAM display only, no debugf/USB/AUX. */
static _Noreturn void drain_stop(const char *where, uint32_t pi)
{
    set_CART_interrupt(0);
    char text[144];
    snprintf(text, sizeof(text),
             "TBFD %s pi=%08x\nfirst=%08x last=%08x\nreads=%u keys=%u\nboot=%08x now=%08x",
             where, (unsigned)pi, (unsigned)drain.first, (unsigned)drain.last,
             (unsigned)drain.reads, drain.keys, (unsigned)profile_boot, (unsigned)t64_pi_read());
    t64_status_data failure = {.phase = "FAILED", .text = text};
    t64_status_update(&failure);
    for (;;) {}
}
#endif

void __wrap_io_write(uint32_t address, uint32_t data)
{
    if (!exit_scope || address != 0x1fff0010u || data != UINT32_MAX) {
        __real_io_write(address, data);
        return;
    }
    if (drain.keys)
        drain_stop("DUP KEY", *PI_STATUS);
    ++drain.keys;
    /* The AUX interrupt handler may itself access the locked aperture. */
    saved_cart_irq = profile_cart_irq_enabled();
    set_CART_interrupt(0);
    __real_io_write(address, data);
    uint32_t pi = *PI_STATUS;
    drain.first = pi;
    const uint32_t start = count_read();
    for (;;) {
        drain.last = pi;
        ++drain.reads;
        if (pi & 4u)
            drain_stop("PI ERROR", pi);
        if (!(pi & 3u))
            return;
        if ((uint32_t)(count_read() - start) >= TICKS_FROM_MS(250))
            drain_stop("TIMEOUT", pi);
        pi = *PI_STATUS;
    }
}

/* Called after the SDK restore and before any register reopen. */
static void check_exit(const struct observation *o)
{
    if (release || cleanup_blocked || drain.keys != 1 || o->armed ||
        (o->pi & 7u) || o->tuple != profile_boot)
        drain_stop("EXIT", o->pi);
}

static void check_reopen(const struct observation *o)
{
    if (reopen || o->armed || (o->pi & 7u) || o->tuple != profile_boot)
        drain_stop("REOPEN", o->pi);
    set_CART_interrupt(saved_cart_irq);
}
