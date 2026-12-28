typedef struct {
    uint32_t start, combine_lo, combine_hi, end;
    uint32_t launch_lo, len_lo, launch_hi, poll_lo, status, busy_lo, idle_hi, final, join_hi;
} stamp;
#ifdef __mips__
#define STATUS_READ() (*PI_STATUS)
#define ATTR __attribute__((noinline, noclone))
#else
#define STATUS_READ() host_status()
#define ATTR
#endif

/* Pre-zero stamps in all arms. PI_STATUS is first read *after* the overlapping
 * kernel returns. An immediately idle poll cannot locate an earlier completion. */
static ATTR bool measure(stamp *s, enum mode m, unsigned bytes, uint32_t cart,
                         uint32_t dram, kernel fn, uint8_t *arg, uint32_t timeout)
{
    bool ok = true;
    s->start = count_read();
    if (m != CPU_ONLY) {
        s->launch_lo = count_read();
        *PI_DRAM_ADDR = dram;
        *PI_CART_ADDR = cart;
        MEMORY_BARRIER();
        s->len_lo = count_read();
        *PI_WR_LEN = bytes - 1;
        MEMORY_BARRIER();
        const uint32_t launch = count_read();
        s->launch_hi = launch;
        if (m == OVERLAP) {
            const uint32_t lo = count_read();
            fn(arg);
            const uint32_t hi = count_read();
            s->combine_lo = lo;
            s->combine_hi = hi;
        }
        const uint32_t poll = count_read();
        uint32_t before = poll, busy = poll;
        const uint32_t first = STATUS_READ();
        uint32_t raw = first;
        while (raw & 3u) {
            busy = before;
            before = count_read();
            if (before - launch >= timeout)
                break;
            raw = STATUS_READ();
        }
        const uint32_t after = count_read();
        ok = !(raw & 7u);
        *PI_STATUS = ok ? 2 : 3;
        MEMORY_BARRIER();
        s->join_hi = count_read();
        s->poll_lo = poll;
        s->status = first;
        s->busy_lo = busy;
        s->idle_hi = after;
        s->final = raw;
    }
    if (ok && (m == CPU_ONLY || m == SERIAL)) {
        const uint32_t lo = count_read();
        fn(arg);
        const uint32_t hi = count_read();
        s->combine_lo = lo;
        s->combine_hi = hi;
    }
    s->end = count_read();
    return ok;
}
