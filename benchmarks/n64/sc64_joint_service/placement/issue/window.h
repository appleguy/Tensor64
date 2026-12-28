typedef struct {
    uint32_t lo, hi, digest;
    bool ok;
} sample;

static uint32_t lut[SLOTS] __attribute__((aligned(16)));

static void init_lut(void)
{
    for (unsigned i = 0; i < SLOTS; ++i)
        lut[i] = slot_cart(i);
}

static uint32_t load_slot(unsigned slot)
{
    return *(const volatile uint32_t *)&lut[slot];
}

#ifdef __mips__
#define WINDOW_ATTR __attribute__((noinline, noclone))
#else
#define WINDOW_ATTR
#endif

/* Same window, one selectable address load and one common launch site.
   A second owner can start only after the first idle acknowledgement. */
static WINDOW_ATTR sample run_window(bool indexed, uint32_t selector, unsigned first,
                                     uint32_t dram, unsigned bytes0, uint32_t cart1,
                                     unsigned bytes1)
{
    uint32_t digest = SEED;
    const uint32_t lo = count_read();
    bool ok = true;
    if (bytes0) {
        const uint32_t cart = indexed ? load_slot(selector) : selector;
        ok = cart != INVALID;
        if (ok)
            begin_pi(dram, cart, bytes0);
    }
    for (unsigned i = 0; ok && i < first; ++i)
        digest = work_block(digest);
    if (ok && bytes1) {
        ok = join_pi(lo);
        if (ok) {
            begin_pi(dram + bytes0, cart1, bytes1);
            for (unsigned i = first; i < BLOCKS; ++i)
                digest = work_block(digest);
        }
    }
    if (ok && bytes0)
        ok = join_pi(lo);
    const uint32_t hi = count_read();
    return (sample){lo, hi, digest, ok};
}
