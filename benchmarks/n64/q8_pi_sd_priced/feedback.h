enum { WINDOWS_PER_BLOCK = 10, BLOCKS = 4, WINDOWS = BLOCKS * WINDOWS_PER_BLOCK };
typedef struct { unsigned n, clean, strikes; } feedback_state;

static bool adaptive(unsigned block)
{
    return block == 1 || block == 2;
}

static uint32_t observation_target(unsigned position)
{
    static const uint32_t first[] = {2150000, 2000000, 2252109};
    return position < sizeof(first) / sizeof(first[0]) ? first[position] : 2000000;
}

static feedback_state feedback_after(feedback_state in, unsigned ready, uint32_t wait, bool adapt)
{
    if (!adapt)
        return (feedback_state){8, 0, 0};

    if (ready == in.n) {
        if (in.n == 8)
            return (feedback_state){8, 0, 0};
        if (in.clean == 3)
            return (feedback_state){in.n + 1, 0, 1};
        return (feedback_state){in.n, in.clean + 1, 0};
    }

    unsigned next = in.n;
    if (in.n == 8) {
        if (ready <= 6 && wait > 147456)
            next = 6;
        else if (wait > 65536)
            next = 7;
    } else if (in.n == 7 && wait > 81920) {
        next = 6;
    }
    if (next == in.n)
        return (feedback_state){in.n, 0, 0};
    if (!in.strikes)
        return (feedback_state){in.n, 0, 1};
    return (feedback_state){next, 0, 0};
}

static window_arm feedback_arm(const char *name, unsigned position, unsigned n)
{
    (void)position;
    return (window_arm){name, 2, n};
}

#ifdef __mips__
static uint32_t count_read(void);

typedef struct {
    feedback_state in, next;
    unsigned ready;
    bool adapt, ok;
    uint32_t lo, hi, wait;
} feedback_receipt;

static void measure_feedback(feedback_receipt *f, unsigned ready, uint32_t first, uint32_t last)
{
    f->ready = ready;
    f->lo = count_read();
    unsigned n = f->in.n, clean = f->in.clean, strikes = f->in.strikes, adapt = f->adapt;
    __asm__ volatile("" : "+r"(ready), "+r"(n), "+r"(clean), "+r"(strikes),
                          "+r"(adapt), "+r"(first), "+r"(last) :: "memory");
    uint32_t wait = last - first;
    feedback_state next = feedback_after((feedback_state){n, clean, strikes}, ready, wait, adapt);
    __asm__ volatile("" :: "r"(next.n), "r"(next.clean), "r"(next.strikes), "r"(wait) : "memory");
    f->hi = count_read();
    f->next = next;
    f->wait = wait;
    f->ok = true;
}
#endif
