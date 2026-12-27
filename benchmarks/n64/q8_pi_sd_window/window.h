enum {
    MIX_SECTOR = 512, MIX_SLAB = 128, MIX_GUARD = 16, MIX_JOBS = 8,
    MIX_SL_CTL = 0x1fff0050, MIX_SL_TAIL = 0x1fff0054, MIX_SL_RING = 0x1fff0800,
    MIX_OPEN = 0x6201, MIX_CLOSE = 0x6202,
    PAGE_SECTORS = 256, PAGE_BYTES = 0x20000, SD_END = 0x03800000,
    PI_START = 0x87000, BAND_BYTES = 52224, BANDS = 32, FIRST_BANDS = 22,
    PI_STRIDE = 0xd000, PI_FRAGMENTS = 43,
    SECOND_COUNT = 1610483, OBSERVE_COUNT = 2252109,
};
_Static_assert(PAGE_BYTES == MIX_SECTOR * PAGE_SECTORS && MIX_JOBS < 63, "list geometry");
_Static_assert(PI_STRIDE % 2048 == 0 && PI_STRIDE >= BAND_BYTES + 2 * MIX_GUARD &&
               PI_START + BANDS * BAND_BYTES < SD_END - MIX_JOBS * PAGE_BYTES,
               "PI destinations and non-overlapping cart ranges");

typedef struct { const char *name; unsigned pattern, jobs; } window_arm;
typedef struct { unsigned expert, page; } window_page;
static const window_arm arms[] = {
    {"c7_0",0,7}, {"r7_1",1,7}, {"j7_2",2,7}, {"j8_3",2,8},
    {"r8_4",1,8}, {"c8_5",0,8}, {"c8_6",0,8}, {"r8_7",1,8},
    {"j8_8",2,8}, {"j7_9",2,7}, {"r7_10",1,7}, {"c7_11",0,7},
};
static const window_page pages[3][MIX_JOBS] = {
    {{0,0},{0,1},{0,2},{0,3},{0,4},{0,5},{0,6},{0,7}},
    {{0,0},{1,0},{2,0},{3,1},{0,1},{1,1},{2,1},{3,0}},
    {{0,0},{5,0},{0,1},{5,1},{0,2},{5,2},{0,3},{5,3}},
};
static const unsigned mixed_offsets[] = {4896,7344,9792,12240,14688,17136};
static const unsigned oracle_pages[] = {8,2,2,2,0,4};
enum { EXPERTS = sizeof(mixed_offsets) / sizeof(mixed_offsets[0]) };

static unsigned sd_cart(const window_arm *arm)
{
    return SD_END - arm->jobs * PAGE_BYTES;
}

static void window_descriptors(const window_arm *arm, uint32_t *words, const uint32_t *lba)
{
    for (unsigned i = 0; i < arm->jobs; ++i) {
        window_page p = pages[arm->pattern][i];
        *words++ = 0xff5;
        *words++ = sd_cart(arm) + i * PAGE_BYTES;
        *words++ = PAGE_BYTES;
        *words++ = lba[p.expert] + p.page * PAGE_SECTORS;
    }
}

static unsigned fragment_bytes(unsigned cart, unsigned remaining)
{
    unsigned room = PAGE_BYTES - cart % PAGE_BYTES;
    if (room > 65536)
        room = 65536;
    return room < remaining ? room : remaining;
}

static void window_plan(void)
{
    REPORT("MIX,WINDOW_PLAN,arms=c7_0/r7_1/j7_2/j8_3/r8_4/c8_5/c8_6/r8_7/j8_8/j7_9/r7_10/c7_11,"
           "jobs=7/8,bands=32,fragments=43,band_bytes=52224,poll_us=50,control=0x0b,second=1610483,observe=2252109\n");
}
