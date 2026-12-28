/* Device and host share the issue loop. CP0 timestamps are absolute uint32_t. */
typedef struct {
    uint32_t launch_lo, len_lo, launch_hi, poll_lo, status, busy_lo, idle_hi, final, join_hi;
} pi_stamp;
static pi_stamp stamps[MAX_FRAGMENTS];
static unsigned completed;

#ifdef __mips__
#define READ_STATUS() (*PI_STATUS)
#define TRAIN_ATTR __attribute__((noinline, noclone))
#else
#define READ_STATUS() host_status()
#define TRAIN_ATTR
#endif

static TRAIN_ATTR bool pi_train(uint32_t destination, unsigned chunk)
{
    for (unsigned off = 0; off < PI_SIZE; off += chunk) {
        pi_stamp *s = &stamps[completed];
        s->launch_lo = count_read();
        *PI_DRAM_ADDR = destination + off;
        *PI_CART_ADDR = PI_CART + off;
        MEMORY_BARRIER();
        s->len_lo = count_read();
        *PI_WR_LEN = chunk - 1;
        MEMORY_BARRIER();
        s->launch_hi = count_read();

        const uint32_t poll = count_read();
        uint32_t before = poll, busy = before;
        const uint32_t first = READ_STATUS();
        uint32_t raw = first;
        while (raw & 3u) {
            busy = before;
            before = count_read();
            if (before - s->launch_hi >= TICKS_FROM_MS(250))
                break;
            raw = READ_STATUS();
        }
        const uint32_t after = count_read();
        bool ok = !(raw & 7u);
        *PI_STATUS = ok ? 2 : 3;
        MEMORY_BARRIER();
        s->join_hi = count_read();
        s->poll_lo = poll;
        s->status = first;
        s->busy_lo = busy;
        s->idle_hi = after;
        s->final = raw;
        ++completed;
        if (!ok)
            return false;
    }
    return true;
}
