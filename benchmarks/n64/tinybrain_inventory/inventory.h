#ifndef T64_INVENTORY_H
#define T64_INVENTORY_H

#include <stdbool.h>
#include <stdint.h>

enum { INV_SECTOR=512, INV_BATCH=16, INV_MAX_EXTENTS=64 };
enum inv_rc { INV_OK, INV_UNSUPPORTED, INV_GEOMETRY, INV_READ, INV_LIMIT };
enum { INV_FAT32=3, INV_EXFAT=4 };
#define INV_TARGET UINT32_C(239386336)

struct inv_volume {
    unsigned type;
    uint32_t vol, heap, fat, bitmap, spc, clusters;
    uint32_t root, bitmap_sectors;
};

typedef bool (*inv_read_fn)(void *ctx, uint32_t lba, unsigned sectors, void *dst);
struct inv_scan {
    inv_read_fn read;
    void *ctx;
    struct inv_volume v;
    uint64_t end;
    uint32_t fat_sectors;
    uint32_t fat_cached, bit_cached;
    _Alignas(16) uint8_t fat_page[INV_SECTOR], bit_page[INV_SECTOR];
    _Alignas(16) uint8_t batch[INV_SECTOR*INV_BATCH];
};

struct inv_free { uint32_t free, max, lba, need; };
struct inv_extent { uint32_t lba, sectors; };
struct inv_map {
    uint32_t count;
    struct inv_extent extent[INV_MAX_EXTENTS];
};

enum inv_rc inv_geometry(struct inv_scan *s);
enum inv_rc inv_map_file(struct inv_scan *s, uint32_t first, uint64_t bytes,
                         bool no_fat_chain, struct inv_map *out);
enum inv_rc inv_free_space(struct inv_scan *s, struct inv_free *out);
bool inv_model_name(const char *name);
bool inv_candidate(const char *name, uint64_t bytes, bool root);

#endif
