/* Ordinary synthetic ROM data with independent full-span readback. */
enum {
    LEFT = 26624, FULL = 52224, UPPER = 25600, QUERY = 28416,
    CARRIER_AT = 0x10081000, CARRIER_SIZE = 0x28000,
    TARGET = 0x641f00, LAND_GUARD = 64,
    WEIGHT_AT = 0x680000, WEIGHT_BYTES = 18528,
    RESERVATION = WEIGHT_AT + WEIGHT_BYTES + LAND_GUARD
};
typedef struct { char name; unsigned offset, dst, bytes; } Landing;
static const Landing landings[] = {
    {'v', 0, TARGET, FULL},
    {'u', LEFT, TARGET + LEFT, UPPER},
    {'q', 0x20000, TARGET, QUERY},
};

#define ARMS "isoosi"
enum { LAND_CASES = sizeof landings / sizeof *landings * (sizeof ARMS - 1) };
_Static_assert(LEFT + UPPER == FULL && LAND_CASES == 18, "matched geometry");
_Static_assert(TARGET + FULL + LAND_GUARD < WEIGHT_AT - LAND_GUARD, "disjoint carriers and weights");

static uint8_t carrier_byte(unsigned offset)
{
    uint32_t x = 0xb0764e97u + offset * 0x9e3779b9u;
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    return (uint8_t)(x ^ (x >> 16));
}

typedef struct { unsigned data, guard; } CarrierErrors;

static CarrierErrors inspect(const volatile uint8_t *target, Landing l, bool active)
{
    CarrierErrors bad = {0};
    for (int i = -LAND_GUARD; i < FULL + LAND_GUARD; ++i) {
        const unsigned addr = TARGET + i;
        if (active && addr >= l.dst && addr < l.dst + l.bytes)
            bad.data += target[i] != carrier_byte(l.offset + addr - l.dst);
        else
            bad.guard += target[i] != 0xa5;
    }
    return bad;
}

static bool valid_landing(Landing l)
{
    return l.bytes && l.bytes <= 65536 && !(l.bytes & 1) &&
           !(l.offset & 1) && !(l.dst & 7) &&
           l.offset < CARRIER_SIZE && l.bytes <= CARRIER_SIZE - l.offset &&
           ((CARRIER_AT + l.offset) & 0x1ffffu) + l.bytes <= 0x20000u &&
           l.dst >= TARGET && l.dst <= TARGET + FULL && l.bytes <= TARGET + FULL - l.dst;
}
