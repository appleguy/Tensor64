/* End-exclusive sizes and address families shared by the guest and host check. */
enum { ACT4_BYTES = 528, ACT6_BYTES = 288, WEIGHT4 = 1152, WEIGHT6 = 1664,
       OUT4 = 64, OUT6 = 32, DMEM_BYTES = 0x1000, CONST_AT = 0xfa0,
       CONFIG_AT = 0xfc0, ROW_TILES = 8 };
typedef struct {
    const char *kind;
    unsigned a[2], w[2], o[2], act, tile, out, banks, pc;
} placement;

static const placement single4 = {
    "s4", {0,0}, {0x640,0}, {0xe00,0}, ACT4_BYTES, WEIGHT4, OUT4, 1, 0,
};
static const placement dual4 = {
    "d4", {0x010,0x230}, {0x640,0xad0}, {0x460,0x4b0}, ACT4_BYTES, WEIGHT4, OUT4, 2, 0,
};
static const placement single6 = {
    "s6", {0,0}, {0x240,0}, {0xf60,0}, ACT6_BYTES, WEIGHT6, OUT6, 1, 0x20,
};

static unsigned weight_bank(unsigned tile) { return tile & 1u; }
static unsigned act_bank(unsigned tile) { return (tile / ROW_TILES) & 1u; }

static bool contains(unsigned word, unsigned start, unsigned bytes)
{
    return word >= start && word-start < bytes;
}

static bool owned(const placement *m, unsigned word)
{
    for (unsigned b = 0; b < m->banks; ++b) {
        if (contains(word,m->a[b],m->act) || contains(word,m->w[b],m->tile) ||
            contains(word,m->o[b],m->out))
            return true;
    }
    return contains(word,CONST_AT,m == &single6 ? 32 : 16) ||
           contains(word,CONFIG_AT,16);
}
