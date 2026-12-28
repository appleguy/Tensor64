enum {
    CART = 0x10000000, ASSET = 0x81000, PAGE = 0x20000, SEAM = 0xa0000,
    CAPACITY = 28416, PREFIX = 17408, SUFFIX = 11008, GUARD = 64,
    ACK_START = 170496, ACK_PREFIX = ACK_START+PREFIX, ACK_END = ACK_PREFIX+SUFFIX,
    GATE_TILES = 24, ROW_TILES_GATE = 8, FIRST_TILES = 6,
    CART_RELOCATION = 0x03740000,
    PREV_SRC = 0x037d4d00-CART_RELOCATION,
    PREFIX_SRC = 0x037dbc00-CART_RELOCATION,
    SUFFIX_SRC = 0x037e0000-CART_RELOCATION,
    PREV_DST = 0x620040, NEXT_DST = 0x600040,
};
static const char arms[] = "usccsusuccus";
enum { CASES = sizeof arms-1 };

_Static_assert(PREFIX+SUFFIX == CAPACITY && CAPACITY == GATE_TILES*sizeof(tile4),
               "complete gate4 packet");
_Static_assert(ACK_PREFIX == 187904 && ACK_END == 198912, "L11 D fence");
_Static_assert(PREV_SRC >= ASSET && !(SEAM%PAGE) &&
               PREV_SRC/PAGE == (PREFIX_SRC-1)/PAGE && !(CART_RELOCATION%PAGE) &&
               PREV_SRC+CAPACITY == PREFIX_SRC && PREFIX_SRC+PREFIX == SUFFIX_SRC &&
               SUFFIX_SRC == SEAM, "native contiguous page cuts");
_Static_assert(!((PREFIX|SUFFIX|PREV_SRC|PREV_DST|NEXT_DST)&63u), "DMA and guard alignment");

static const uint8_t first_rows[] = {0,1,2,3,4,5, 8,9,10,11,12,13, 16,17,18,19,20,21};
static const uint8_t last_rows[] = {6,7, 14,15, 22,23};

#ifndef N64
static unsigned tile_index(unsigned first, unsigned n, unsigned ordinal)
{
    return ordinal/n*ROW_TILES_GATE+first+ordinal%n;
}

#endif

static bool try_suffix(unsigned status)
{
    return !(status&7u);
}

static void fixture(bool successor)
{
    fixture_salt = successor ? 0x5d3a701bu : 0;
    make_fixture(shapes[0]);
    repack(shapes[0]);
}

static uint8_t packet_byte(unsigned offset)
{
    const tile4 *tile = &packed.q4[offset/sizeof(tile4)];
    const unsigned j = offset%sizeof(tile4);
    if (j < Q4_DMA)
        return tile->bytes[j];
    return (uint8_t)(tile->halves[j/2] >> (j%2 ? 0 : 8));
}
