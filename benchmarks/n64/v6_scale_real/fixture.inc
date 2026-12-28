/* Source binary16 values shared with the donor's native Q6 block generator. */
static bool edge_fixture;

static uint16_t outer(unsigned row, unsigned slab)
{
    static const uint16_t edge[] = {
        0x0000, 0x0001, 0x8001, 0x03ff, 0x83ff, 0x0400, 0x8400,
        0x081c, 0x8c7d, 0x17ff, 0x97ff, 0x9800, 0x017f,
    };
    return edge_fixture ? edge[(row+3*slab) % (sizeof edge/sizeof *edge)]
                        : (uint16_t)(0x0400 | (pattern(row,slab,0,3)&1023));
}

/* Independent positive/negative binary16 decode for the finite test oracle.
 * The multiple of 2^-24 is used only for actual binary16 subnormals here. */
static float ieee_reference(uint16_t h)
{
    const unsigned e = (h >> 10) & 31;
    const unsigned m = h & 1023;
    const uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    if (e)
        return from_bits(sign | ((e+112) << 23) | (m << 13));
    return from_bits(bits((float)m * 0x1p-24f) | sign);
}
