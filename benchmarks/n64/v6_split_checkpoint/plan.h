
enum {
    PI_PAGE = 131072, CART = 0x10000000, ASSET = 0x81000, SEAM = 0xa0000,
    TARGET = 0x600040, GUARD = 64, CAPACITY = 26880,
    LOW = 12544, HIGH = 14336, ACK_START = 642816,
    RESERVATION = TARGET+CAPACITY+GUARD,
    HALF_TILES = 4, HALF_SWEEP = 2*HALF_TILES,
};
static const char arms[] = "scsccscsscuu";
enum { CASES = sizeof arms - 1 };

_Static_assert(LOW+HIGH == CAPACITY && CAPACITY == 16*sizeof(tile6), "packet bytes");
_Static_assert(SEAM%PI_PAGE == 0 && LOW <= PI_PAGE && HIGH <= PI_PAGE &&
               ((SEAM|LOW|HIGH|TARGET)&15) == 0, "PI source and destination alignment");
_Static_assert(ACK_START+LOW == 5*PI_PAGE, "physical witness geometry");

static unsigned half_tile(unsigned half, unsigned ordinal)
{
    return (ordinal/HALF_TILES)*2*HALF_TILES + half*HALF_TILES + ordinal%HALF_TILES;
}

/* The predecessor's current band is fully observed. Only PI status can
 * veto the extra issue. IRQ is a latched completion and is cleared on join. */
static bool try_low(unsigned status)
{
    return (status&7u) == 0;
}

static void make_packet(bool successor)
{
    edge_fixture = true;
    fixture_salt = successor ? 0x5d3a701bu : 0;
    make_fixture(shapes[0]);
    repack(shapes[0]);
    prepare(shapes[0]);
}
