enum { WINDOWS_PER_BLOCK = 8, BLOCKS = 4, WINDOWS = BLOCKS * WINDOWS_PER_BLOCK };
typedef struct { unsigned n, clean; } feedback_state;

static bool adaptive(unsigned block)
{
    return block == 1 || block == 2;
}

static unsigned window_pattern(unsigned position)
{
    return position >= 4 && position <= 6 ? 0 : 2;
}

static feedback_state feedback_after(feedback_state in, unsigned ready, bool adapt)
{
    if (!adapt || (in.n == MIX_JOBS && ready == MIX_JOBS))
        return (feedback_state){MIX_JOBS, 0};
    if (ready < in.n)
        return (feedback_state){ready ? ready : 1, 0};
    if (++in.clean == 4)
        return (feedback_state){in.n + 1, 0};
    return in;
}

static window_arm feedback_arm(const char *name, unsigned position, unsigned n)
{
    return (window_arm){name, window_pattern(position), n};
}

#ifdef __mips__
static uint32_t count_read(void);

typedef struct {
    feedback_state in, next;
    unsigned ready;
    bool adapt, ok;
    uint32_t lo, hi;
} feedback_receipt;

static void measure_feedback(feedback_receipt *f, unsigned ready)
{
    f->ready = ready;
    f->lo = count_read();
    /* Keep the inputs and outputs of the measured calculation inside the stamps. */
    unsigned n = f->in.n, clean = f->in.clean, adapt = f->adapt;
    __asm__ volatile("" : "+r"(ready), "+r"(n), "+r"(clean), "+r"(adapt) :: "memory");
    feedback_state next = feedback_after((feedback_state){n, clean}, ready, adapt);
    __asm__ volatile("" :: "r"(next.n), "r"(next.clean) : "memory");
    f->hi = count_read();
    f->next = next;
    f->ok = true;
}
#endif
