enum {
    PI_PAGE = 131072, CART = 0x10000000, ASSET = 0x81000,
    TARGET = 0x600040, CAPACITY = 65536, GUARD = 64,
    RESERVATION = TARGET+CAPACITY+GUARD,
};

typedef struct {
    unsigned shape_id, bytes;
    bool edge, fixed, dual_only;
    const char *scale;
} layout;

static const layout layouts[] = {
    {0, 26880, true,  true,  false, "signed"},
    {1, 65520, true,  true,  false, "signed"},
    {1, 65520, false, true,  true,  "fixedpos"},
    {1, 65520, false, false, true,  "legacypos"},
};
enum { LAYOUTS = sizeof layouts / sizeof *layouts, CASES = 48 };

_Static_assert(sizeof(tile6) == 1680 && Q6_DMA == 1664, "Q6 packet ABI");
_Static_assert(TARGET % GUARD == 0 && RESERVATION <= 0x7c0000, "landing guard");

static unsigned source_addr(unsigned k) { return ASSET+k*PI_PAGE; }

static bool valid_geometry(unsigned k, unsigned bytes)
{
    if (k >= LAYOUTS || !bytes || bytes > CAPACITY || bytes != layouts[k].bytes)
        return false;
    const unsigned src = source_addr(k);
    return !((bytes|src|TARGET)&15u) && src%PI_PAGE+bytes <= PI_PAGE;
}

static unsigned packed_bytes(shape p) { return tile_count(p)*sizeof(tile6); }

static void make_packet(layout l, bool next)
{
    edge_fixture = l.edge;
    /* Keep V6Q's resident fixture intact. Rotate the successor values without
     * changing the arithmetic, order, geometry or signed scale edge cases. */
    fixture_salt = next ? 0x5d3a701bu : 0;
    const shape p = shapes[l.shape_id];
    make_fixture(p);
}

static const char *arms(layout l)
{
    return l.dual_only ? "iaaiaiia" : "iaaiiaaiaiiaaiia";
}

static char bank_at(layout l, unsigned j)
{
    return l.dual_only ? 'd' : "ssddddssddssssdd"[j];
}
