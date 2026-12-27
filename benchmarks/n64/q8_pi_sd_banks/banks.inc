/* Independent, read-only SD windows. The bank selector affects neither
 * the file position nor the dense head's cart address or PI geometry. */
enum {
    MIX_CART = 0x00800000, MIX_STRIDE = 0x00140000, MIX_BANK_BYTES = 0x01000000,
    MIX_GROUPS = 4, MIX_GROUP_SECTORS = 581, MIX_TAIL = 124,
    MIX_MAX_JOBS = MIX_WINDOWS * (MIX_GROUPS * 4 + 1),
    MIX_TRACE_LIMIT = 2560,
};
_Static_assert(PIPE_OFFSET + PIPE_BANDS * PIPE_BYTES <= MIX_CART &&
               (unsigned)MIX_BYTES <= MIX_STRIDE && MIX_CART + 2 * MIX_STRIDE + MIX_BYTES <= MIX_BANK_BYTES &&
               2 * MIX_BANK_BYTES + MIX_CART + 2 * MIX_STRIDE + MIX_BYTES <= 0x03800000,
               "dense, SD windows and USB must be disjoint");
_Static_assert(MIX_GROUPS * MIX_GROUP_SECTORS + MIX_TAIL == MIX_SECTORS &&
               MIX_MAX_JOBS == 51 && MIX_MAX_JOBS < 63, "one publication from reset");

typedef struct {
    const char *name;
    unsigned bank, parts;
} bank_arm;

static const bank_arm bank_cases[] = {
    {"s3_0", 0, 3}, {"d3_1", 2, 3}, {"d4_2", 2, 4}, {"s4_3", 0, 4},
    {"s4_4", 0, 4}, {"d4_5", 2, 4}, {"d3_6", 2, 3}, {"s3_7", 0, 3},
};
static const unsigned mixed_offsets[MIX_WINDOWS] = {4896, 7344, 4896};

static uint32_t bank_cart(const bank_arm *arm, unsigned window)
{
    return MIX_CART + arm->bank * MIX_BANK_BYTES + window * MIX_STRIDE;
}

static unsigned bank_jobs(const bank_arm *arm)
{
    return MIX_WINDOWS * (MIX_GROUPS * arm->parts + 1);
}

/* Three or four cuts per group. The 124-sector control tail occurs once
 * per window. Only the used descriptors are transferred to the list. */
static void mixed_descriptors(const bank_arm *arm, uint32_t *words,
                              const uint32_t lba[MIX_WINDOWS])
{
    static const unsigned three[] = {256, 256, 69};
    static const unsigned four[] = {194, 193, 121, 73};
    const unsigned *sizes = arm->parts == 3 ? three : four;
    const unsigned count = MIX_GROUPS * arm->parts;
    for (unsigned w = 0; w < MIX_WINDOWS; ++w) {
        unsigned sector = 0;
        for (unsigned j = 0; j <= count; ++j) {
            unsigned n = j == count ? MIX_TAIL : sizes[j % arm->parts];
            *words++ = ((n - 1) << 4) | 5;
            *words++ = bank_cart(arm, w) + sector * MIX_SECTOR;
            *words++ = n * MIX_SECTOR;
            *words++ = lba[w] + sector;
            sector += n;
        }
    }
}

/* The cursor counts 16-bit words from 0x800. A full capture cannot
 * establish completeness, even if the device flag was still clear. */
static bool bank_trace_ok(unsigned reg)
{
    unsigned next = reg & 0x1fff;
    return !(reg & 0x6001) && next > 0x800 && next < 0x800 + 2 * MIX_TRACE_LIMIT;
}

#ifndef __mips__
static bool mixed_host_plan(void)
{
    static const unsigned cuts[2][5] = {{0, 256, 512, 581}, {0, 194, 387, 508, 581}};
    const uint32_t lba[] = {104896, 107344, 104896};
    for (unsigned pass = 0; pass < 8; ++pass) {
        const bank_arm *arm = &bank_cases[pass];
        const unsigned parts = (pass >= 2 && pass < 6) ? 4 : 3;
        const unsigned bank = (pass == 1 || pass == 2 || pass == 5 || pass == 6) ? 2 : 0;
        const unsigned *edges = cuts[parts - 3];
        const unsigned jobs = parts == 3 ? 39 : 51;
        uint32_t words[4 * MIX_MAX_JOBS] = {0};
        if (arm->parts != parts || arm->bank != bank || bank_jobs(arm) != jobs)
            return false;
        mixed_descriptors(arm, words, lba);
        for (unsigned w = 0; w < MIX_WINDOWS; ++w) {
            uint32_t cart = (bank ? 0x02800000 : 0x00800000) + 0x140000 * w;
            if (bank_cart(arm, w) != cart || lba[w] != 100000 + mixed_offsets[w])
                return false;
            for (unsigned j = 0; j < jobs / 3; ++j) {
                const uint32_t *job = words + 4 * (w * (jobs / 3) + j);
                const unsigned k = j % parts;
                const unsigned first = 581 * (j / parts) + edges[k];
                const unsigned n = j == 4 * parts ? 124 : edges[k + 1] - edges[k];
                if (job[0] != (((n - 1) << 4) | 5) || job[1] != cart + first * 512 ||
                    job[2] != n * 512 || job[3] != lba[w] + first)
                    return false;
            }
        }
    }
    /* 0x0b emits three markers and four SD states/job. A type-0
     * extension consumes 8176 ticks. One second is a budget example,
     * not a deadline on the dense compute or a bound on elapsed time. */
    unsigned events = 3 + 4 * MIX_MAX_JOBS + 1000000000u / (8176 * 320);
    unsigned cursor = 0x800 + 2 * events;
    return events == 589 && bank_trace_ok(0x8000 | cursor) &&
           !bank_trace_ok(cursor | 0x2000) && !bank_trace_ok(cursor | 0x4000) &&
           bank_trace_ok(0x1bfe) && !bank_trace_ok(0x1c00) &&
           !bank_trace_ok(0x800) && !bank_trace_ok(0x801);
}
#endif
