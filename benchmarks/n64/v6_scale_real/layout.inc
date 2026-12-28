enum { DMEM_BYTES = 4096, CONST_AT = 0xfa0, CONFIG_AT = 0xfc0 };
typedef struct {
    const char *kind;
    unsigned a[2], w[2], o[2], act, tile, out, banks, pc;
} placement;

static const placement single6 = {
    "s6", {0,0}, {0x240,0}, {0xf60,0}, 288,1680-16,32,1,0x20,
};
static const placement dual6 = {
    "d6", {0,0x120}, {0x240,0x8c0}, {0xf40,0xf60}, 288,1680-16,32,2,0x20,
};

_Static_assert(2*288 == 0x240 && 0x240+1664 == 0x8c0 &&
               0x8c0+1664 == 0xf40 && 0xf40+32 == 0xf60 &&
               0xf60+32 <= CONST_AT && CONST_AT+32 == CONFIG_AT &&
               CONFIG_AT+16 <= DMEM_BYTES, "Q6 two-bank geometry");

static unsigned weight_bank(unsigned tile) { return tile & 1u; }
static unsigned act_bank(shape p, unsigned tile) { return (tile / tile_rows(p)) & 1u; }

static bool contains(unsigned word, unsigned start, unsigned bytes)
{
    return word >= start && word-start < bytes;
}

static unsigned owners(const placement *m, unsigned off)
{
    unsigned count = contains(off,CONST_AT,32) + contains(off,CONFIG_AT,16);
    for (unsigned b = 0; b < m->banks; ++b)
        count += contains(off,m->a[b],m->act) + contains(off,m->w[b],m->tile) +
                 contains(off,m->o[b],m->out);
    return count;
}

static bool owned(const placement *m, unsigned off) { return owners(m,off) != 0; }
