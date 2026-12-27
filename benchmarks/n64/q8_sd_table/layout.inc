enum {
    PERMANENT_SLOT = EARLY_JOBS, PERMANENT_CART = 0x02e60000,
    A0 = 0, A1, A2, B0 = 4, B1, B2, C0 = 8, C1, D0 = 12, D1,
};
_Static_assert(CART_SCRATCH + SD_BYTES < PERMANENT_CART - SECTOR_BYTES &&
               PERMANENT_CART % PI_PAGE == 0 &&
               PERMANENT_CART + PI_PAGE + SECTOR_BYTES < EARLY_CART - SECTOR_BYTES,
               "permanent B0 and guards are disjoint from scratch and landing");

typedef struct {
    unsigned label, code, fold, step, layer;
    uint8_t owners[EARLY_JOBS];
    bool permanent;
} table_layout;

static const table_layout layouts[] = {
    {3222, 437, 2,108,10, {A0,A1,B1,D0,D1,C0,C1,A2}, true},
    {3320, 460, 0,  1, 0, {A0,C0,B0,A1,A2,C1,B1,B2}, false},
    {2222, 312, 1, 60, 1, {A0,A1,B0,B1,C0,C1,D0,D1}, false},
};
static const table_layout *layout;
static uint8_t route_slot[DUO_BUNDLES][4], route_depth[DUO_BUNDLES];

static void use_layout(unsigned index)
{
    layout = &layouts[index];
    for (unsigned rank = 0; rank < DUO_BUNDLES; ++rank)
        for (unsigned page = 0; page < 4; ++page)
            route_slot[rank][page] = UINT8_MAX;
    for (unsigned slot = 0; slot < EARLY_JOBS; ++slot) {
        unsigned owner = layout->owners[slot];
        route_slot[owner / 4][owner % 4] = slot;
    }
    if (layout->permanent)
        route_slot[1][0] = PERMANENT_SLOT;
    for (unsigned rank = 0; rank < DUO_BUNDLES; ++rank) {
        unsigned depth = 0;
        while (depth < 4 && route_slot[rank][depth] != UINT8_MAX)
            ++depth;
        route_depth[rank] = depth;
    }
}

static unsigned slot_owner(unsigned slot)
{
    return slot == PERMANENT_SLOT ? B0 : layout->owners[slot];
}

static unsigned slot_cart(unsigned slot)
{
    return slot == PERMANENT_SLOT ? PERMANENT_CART : EARLY_CART + slot * PI_PAGE;
}

static unsigned owner_sector(unsigned owner)
{
    return ((owner / 4) & 1 ? 7344u : 4896u) + (owner % 4) * EARLY_SECTORS;
}
