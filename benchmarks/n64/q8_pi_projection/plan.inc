enum {
    PROJ_PAGE = 0x20000, PROJ_START = 19, PROJ_CROSS = 63, PROJ_POST = 8,
    PROJ_REPLACE = 0x02f20000, PROJ_LANDING = 0x03700000, PROJ_END = 0x03800000,
    MIX_SL_CTL = 0x1fff0050, MIX_SL_TAIL = 0x1fff0054, MIX_SL_RING = 0x1fff0800,
    MIX_FW_STATUS = 0x1fff0000, MIX_FW_ARG0 = 0x1fff0004, MIX_FW_ARG1 = 0x1fff0008,
    MIX_LIST_ON = 1u << 31, MIX_LIST_ERROR = 1u << 30, MIX_LIST_BUSY = 1u << 15,
    PROJ_SECTORS = PROJ_PAGE / 512, PROJ_TOKEN = 31920,
};
_Static_assert(PROJ_REPLACE + PROJ_CROSS * PROJ_PAGE == PROJ_LANDING, "replaceable pages");
_Static_assert(PROJ_LANDING + PROJ_POST * PROJ_PAGE == PROJ_END, "landing pages");
static const unsigned projection_file_sector[8] = {
    4896, 17136, 5152, 17392, 5408, 17648, 5664, 17904
};
static const uint8_t projection_post_expected[8] = {8, 9, 14, 15, 18, 19, 46, 47};

#include "expected.inc"

typedef struct {
    uint32_t type, cart, bytes, lba;
} projection_desc;
_Static_assert(sizeof(projection_desc) == 16, "Image C descriptor");

static projection_desc projection_page(uint32_t file_lba, unsigned i,
                                       uint32_t base, unsigned slot)
{
    return (projection_desc){0xff5, base + slot * PROJ_PAGE, PROJ_PAGE,
                             file_lba + projection_file_sector[i % 8]};
}

static unsigned projection_stage_first(unsigned first, unsigned jobs)
{
    unsigned available = 64 - (first & 63);
    return jobs < available ? jobs : available;
}

static unsigned projection_observed(unsigned first, uint32_t raw)
{
    return first + (((raw >> 16) - first) & 63);
}

/* In the synthetic prefill the six retained slots already have their refresh
 * bytes. Every replaced slot has a different donor witness. */
static bool projection_prior(uint8_t prior[PROJ_CROSS])
{
    memset(prior, 0xff, PROJ_CROSS);
    for (unsigned i = 0; i < PROJ_CROSS; ++i) {
        unsigned slot = projection_expected[i] & 63;
        if (slot >= PROJ_CROSS || prior[slot] != 0xff)
            return false;
        prior[slot] = (i + (i < 57)) % 8;
    }
    return true;
}

#ifndef __mips__
static bool projection_host_plan(void)
{
    static struct projection_state st;
    uint8_t prior[PROJ_CROSS];
    if (!projection_prior(prior) ||
        projection_choose(&st, projection_tops, projection_previous) != 57 ||
        memcmp(st.jobs, projection_expected, sizeof(projection_expected)) ||
        projection_post(&st, PROJ_TOKEN) != 8 ||
        memcmp(st.post, projection_post_expected, sizeof(projection_post_expected)))
        return false;

    for (unsigned cross = 0; cross < 2; ++cross) {
        unsigned first[] = {0, 19, cross ? 82 : 19};
        unsigned count[] = {19, cross ? 63 : 0, 8};
        unsigned cut[] = {19, cross ? 45 : 0, 8};
        for (unsigned phase = 0; phase < 3; ++phase) {
            if (projection_stage_first(first[phase], count[phase]) != cut[phase])
                return false;
            for (unsigned i = 0; i <= count[phase]; ++i)
                if (projection_observed(first[phase], ((first[phase]+i)&63) << 16) != first[phase]+i)
                    return false;
        }
    }

    for (unsigned i = 0; i < PROJ_CROSS; ++i) {
        unsigned slot = projection_expected[i] & 63;
        projection_desc d = projection_page(100000, i, PROJ_REPLACE, slot);
        if (d.type != 0xff5 || d.cart != PROJ_REPLACE + slot * PROJ_PAGE ||
            d.cart + d.bytes > PROJ_LANDING || d.bytes != PROJ_PAGE ||
            d.lba != 100000 + projection_file_sector[i % 8] ||
            ((prior[slot] == i % 8) != (i >= 57)))
            return false;
    }
    for (unsigned i = 0; i < PROJ_POST; ++i) {
        projection_desc d = projection_page(100000, i, PROJ_LANDING, i);
        if (d.cart + d.bytes > PROJ_END || d.lba + PROJ_SECTORS > 118160)
            return false;
    }
    return true;
}
#endif
