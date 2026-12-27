enum {
    ARENA_PHYS = 0x0007f800, ARENA_END = 0x00244000,
    QUARTET_LOW = 0x00080000, QUARTET_HIGH = 0x00180000,
    STRIDE = 0xe000,
};
_Static_assert(QUARTET_HIGH - QUARTET_LOW == 0x100000 &&
               STRIDE % 2048 == 0 && STRIDE >= BAND_BYTES + 2 * MIX_GUARD,
               "paired destination spacing");

typedef struct { window_arm sd; unsigned target; bool high; } vi_arm;
static const vi_arm vi_arms[] = {
    {{"low196_0",1,8},196,false},  {{"high196_1",1,8},196,true},
    {{"high430_2",1,8},430,true},  {{"low430_3",1,8},430,false},
    {{"low430_4",1,8},430,false},  {{"high430_5",1,8},430,true},
    {{"high196_6",1,8},196,true},  {{"low196_7",1,8},196,false},
};

static unsigned pi_phys(unsigned band, bool high)
{
    if (band < 8) {
        const bool upper = high != (band >= 4);
        return (upper ? QUARTET_HIGH : QUARTET_LOW) + (band % 4) * STRIDE;
    }
    if (band < 22)
        return 0xb8000 + (band - 8) * STRIDE;
    return 0x1b8000 + (band - 22) * STRIDE;
}
