typedef struct {
    uint32_t launch_lo, len_lo, launch_hi, poll_lo, status;
    uint32_t seen_busy, first_busy_lo, last_busy_lo, status_hi, final, idle, join_hi;
} stamp;

#ifdef __mips__
#define MEASURE_ATTR __attribute__((noinline, noclone))
#define STATUS_READ() (*PI_STATUS)
#else
#define MEASURE_ATTR
#define STATUS_READ() host_status()
#endif

/* Caller owns PI at idle. BOOT/FAST and all logging stay outside this path. */
static MEASURE_ATTR bool measure(fragment f, stamp *s, uint32_t timeout)
{
    const uint32_t launch_lo = count_read();
    *PI_DRAM_ADDR = f.dram;
    *PI_CART_ADDR = f.cart;
    MEMORY_BARRIER();
    const uint32_t len_lo = count_read();
    *PI_WR_LEN = f.bytes - 1;
    MEMORY_BARRIER();
    const uint32_t launch_hi = count_read();
    const uint32_t poll_lo = count_read();
    uint32_t before = poll_lo;
    const uint32_t first = STATUS_READ();
    uint32_t raw = first;
    uint32_t last_busy = 0;
    while (raw & 3u) {
        last_busy = before;
        before = count_read();
        if (before - launch_hi >= timeout)
            break;
        raw = STATUS_READ();
    }
    const uint32_t status_hi = count_read();
    const bool idle = !(raw & 3u);
    const bool ok = !(raw & 7u);
    *PI_STATUS = ok ? 2 : 3;
    MEMORY_BARRIER();
    const uint32_t join_hi = count_read();
    const bool seen_busy = (first & 3u) != 0;
    *s = (stamp){launch_lo, len_lo, launch_hi, poll_lo, first, seen_busy,
                 seen_busy ? poll_lo : 0, last_busy, status_hi, raw, idle, join_hi};
    return ok;
}
