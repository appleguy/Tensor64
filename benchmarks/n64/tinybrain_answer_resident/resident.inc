/* One immutable file binding and an exclusive cart grant for this session.
 * The generated table uses file-relative sectors and absolute PI addresses. */
struct resident_span { uint32_t sector, count, cart; };
#include "resident_map.inc"

#define RESIDENT_COUNT (sizeof resident_map / sizeof resident_map[0])
static bool resident_live[RESIDENT_COUNT], resident_bound;
static uint32_t resident_base;
static uint64_t resident_fills, resident_hits, resident_sectors;

static void resident_clear(void)
{
    memset(resident_live, 0, sizeof resident_live);
}

static bool resident_bind(uint32_t base, uint32_t bytes,
                          uint32_t grant_start, uint32_t grant_end)
{
    /* Rebinding is a session entry point, after handback of any prior owner. */
    if (plan.valid || pending.valid || drain_pending || cleanup_blocked || fast_error)
        return false;
    resident_clear();
    resident_bound = dual_available && bytes == RESIDENT_FILE_BYTES &&
        grant_start <= RESIDENT_GRANT_START && grant_end >= RESIDENT_GRANT_END &&
        base <= UINT32_MAX - (bytes - 1) / SD_SECTOR;
    resident_base = base;
    return resident_bound;
}

static size_t resident_find(uint32_t lba, uint32_t count)
{
    if (!resident_bound || lba < resident_base)
        return RESIDENT_COUNT;
    const uint32_t sector = lba - resident_base;
    size_t lo = 0, hi = RESIDENT_COUNT;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        const struct resident_span *p = &resident_map[mid];
        if (p->sector == sector && p->count == count)
            return mid;
        if (p->sector < sector || (p->sector == sector && p->count < count))
            lo = mid + 1;
        else
            hi = mid;
    }
    return RESIDENT_COUNT;
}

static uint32_t resident_target(size_t entry, unsigned page)
{
    return entry == RESIDENT_COUNT ? CART + page * STAGE_SPAN : resident_map[entry].cart;
}
