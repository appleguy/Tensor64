/* Fixed train. Keep the launch reference and timeout in registers to avoid
 * alternating cached loads in the busy poll. The link check enforces that. */
typedef struct {
    uint32_t launch_lo, len_lo, launch_hi, poll_lo, status, busy_lo, idle_hi, final, join_hi, vi, vi_hi;
} pi_stamp;
static pi_stamp stamps[MAX_TRANSFERS];
static unsigned completed;
#ifdef __mips__
#define READ_STATUS() (*PI_STATUS)
#define TRAIN_ATTR __attribute__((noinline, noclone))
#else
#define READ_STATUS() host_status()
#define TRAIN_ATTR
#endif

static TRAIN_ATTR bool pi_train(unsigned n, unsigned bytes, uint32_t timeout)
{
    for (unsigned i = 0; i < n; ++i) {
        pi_stamp *s = stamps + i;
        s->launch_lo = count_read();
        *PI_DRAM_ADDR = jobs[i].dram;
        *PI_CART_ADDR = jobs[i].cart;
        MEMORY_BARRIER();
        s->len_lo = count_read();
        *PI_WR_LEN = bytes - 1;
        MEMORY_BARRIER();
        const uint32_t launch = count_read();
        s->launch_hi = launch;
        const uint32_t poll = count_read();
        uint32_t before = poll, busy = poll;
        const uint32_t first = READ_STATUS();
        uint32_t raw = first;
        while (raw & 3u) {
            busy = before;
            before = count_read();
            if (before - launch >= timeout)
                break;
            raw = READ_STATUS();
        }
        const uint32_t after = count_read();
        const bool ok = !(raw & 7u);
        *PI_STATUS = ok ? 2 : 3;
        MEMORY_BARRIER();
        s->join_hi = count_read();
        s->vi = current_line();
        s->vi_hi = count_read();
        s->poll_lo = poll;
        s->status = first;
        s->busy_lo = busy;
        s->idle_hi = after;
        s->final = raw;
        completed = i + 1;
        if (!ok)
            return false;
    }
    return true;
}
