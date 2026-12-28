enum {
    PI_PAGE = 131072, CART = 0x10000000, ASSET = 0x81000,
    TARGET = 0x600040, CAPACITY = 32768, GUARD = 64,
    RESERVATION = TARGET+CAPACITY+GUARD, SHAPES = 4,
};
static const unsigned lengths[SHAPES] = {28416,28416,18944,26880};

static unsigned source_addr(unsigned shape_id) { return ASSET+shape_id*PI_PAGE; }

static bool valid_geometry(unsigned shape_id, unsigned bytes)
{
    if (shape_id >= SHAPES || bytes != lengths[shape_id] || !bytes || bytes > CAPACITY)
        return false;
    unsigned src = source_addr(shape_id);
    return !((bytes|src|TARGET)&15u) && src%PI_PAGE+bytes <= PI_PAGE;
}

static uint32_t salt_case(unsigned shape_id, bool next)
{
    return 0x1234567u*shape_id ^ (next ? 0x5d3a701bu : 0);
}

static unsigned packed_bytes(shape p)
{
    return tile_count(p)*(p.q6 ? sizeof(tile6) : sizeof(tile4));
}
