/* Retain the V6 dense-store layout and bypass the old CPU router packer. */
#include <stdbool.h>
#include <stdint.h>

#include "../../tinybrain/v8_staged_file.h"

enum {
    ROUTERS = 12, RAW_BYTES = 73728, PACKED_BYTES = 36912,
    TRANSFER_BYTES = 37376, SECTOR = 512, NATIVE_LBA = 15668224
};

struct dense_extent {
    uint32_t offset, useful, start, padded;
};

extern const struct dense_extent rr_extents[];
extern const struct dense_extent *rr_active;
extern uint8_t rr_store[];
extern uint8_t *rr_home[];
extern bool rr_ready[], rr_packed[];
extern unsigned rr_count, rr_chunks;
extern const struct v8_staged_file rr_native;
extern void rr_grant(void *context, uint32_t lba, uint32_t sectors, void *ram);
extern void rr_account(unsigned chunks, unsigned transferred, unsigned used);
extern uint32_t rr_original_card(void *controller, uint32_t lba, uint32_t sectors);

#if ROUTER_CARD_LBA
uint32_t router_card(void *controller, uint32_t lba, uint32_t sectors)
{
    /* The existing reader validates the lease and logical native extent.
     * Translate only its exact, synchronous packed-router transaction. */
    const struct dense_extent *extent = rr_active;
    const unsigned layer = rr_count;
    if (extent && layer < ROUTERS && sectors == TRANSFER_BYTES / SECTOR &&
        extent->useful == PACKED_BYTES && extent->padded == TRANSFER_BYTES &&
        lba == NATIVE_LBA + extent->offset / SECTOR)
        return ROUTER_CARD_LBA + layer * (TRANSFER_BYTES / SECTOR);
    return rr_original_card(controller, lba, sectors);
}
#endif

const uint8_t *router_ready(uint32_t offset, unsigned bytes)
{
    if (bytes != RAW_BYTES || rr_active)
        return 0;

    unsigned layer = 0;
    while (layer < ROUTERS && rr_extents[layer].offset != offset)
        ++layer;
    if (layer == ROUTERS)
        return 0;
    if (rr_home[layer]) {
        rr_account(0, 0, PACKED_BYTES);
        return rr_home[layer];
    }

    /* The last partial sector can enter the next home's first 464 bytes.
     * Publish strictly in layer order so that destination is still unused. */
    if (layer != rr_count || rr_extents[layer].useful != RAW_BYTES)
        return 0;
    const uint32_t source = (offset + SECTOR - 1) & ~(SECTOR - 1);
    unsigned start = rr_extents[0].start + layer * PACKED_BYTES;
    if (start > rr_extents[ROUTERS].start ||
        TRANSFER_BYTES > rr_extents[ROUTERS].start - start ||
        TRANSFER_BYTES > RAW_BYTES - (source - offset))
        return 0;

    const struct dense_extent extent = {source, PACKED_BYTES, start, TRANSFER_BYTES};
    uint8_t *const home = rr_store + start;
    rr_chunks = 0;
    rr_active = &extent;
    /* The native file reader accepts only preplanned source shapes. Admit the
     * packed singleton through the same transport grant and read callback. */
    const uint32_t sectors = TRANSFER_BYTES / SECTOR;
    const uint32_t lba = NATIVE_LBA + source / SECTOR;
    rr_grant(rr_native.context, lba, sectors, home);
    const int loaded = rr_native.read_sectors(rr_native.context, lba, sectors, home);
    rr_active = 0;
    if (loaded || rr_chunks != 1)
        return 0;
    rr_home[layer] = home;
    rr_ready[layer] = rr_packed[layer] = true;
    ++rr_count;
    rr_account(1, TRANSFER_BYTES, PACKED_BYTES);
    return home;
}

/* — t64-build (gpt-6.2-sol, medium) */
