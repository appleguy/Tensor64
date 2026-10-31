#ifndef T64_ROUTE_LOCALITY_H
#define T64_ROUTE_LOCALITY_H
#include <stdint.h>
enum {
    RLP_EXPERTS = 4,
    RLP_TILES_PER_EXPERT = 300,
    RLP_TILE_BYTES = 8192,
    RLP_TILE_COUNT = RLP_EXPERTS * RLP_TILES_PER_EXPERT,
    RLP_ROM_BYTES = 0x1000000,
    RLP_TILE_ROM_OFFSET = 0x300000,
    RLP_CAPTURE_OFFSET = 0x200000,
    RLP_CAPTURE_MAX_BYTES = 0x2000,
    RLP_CART_BASE = 0x10000000,
    RLP_CAPTURE_CART = RLP_CART_BASE + RLP_CAPTURE_OFFSET,
    RLP_TILE_CART = RLP_CART_BASE + RLP_TILE_ROM_OFFSET,
    RLP_MODES = 4,
    RLP_GROUPED_SERIAL = 0,
    RLP_GROUPED_OVERLAP = 1,
    RLP_INTERLEAVED_SERIAL = 2,
    RLP_INTERLEAVED_OVERLAP = 3
};
#ifdef RLP_EMU_FULL_FOOTPRINT
#define RLP_RUN_TILES RLP_TILE_COUNT
#define RLP_TILES_IN_TRACE_ROUTE RLP_TILES_PER_EXPERT
#elif defined(RLP_EMU_SMOKE)
#define RLP_RUN_TILES 8u
#define RLP_TILES_IN_TRACE_ROUTE 2u
#else
#define RLP_RUN_TILES RLP_TILE_COUNT
#define RLP_TILES_IN_TRACE_ROUTE RLP_TILES_PER_EXPERT
#endif
static inline unsigned rlp_route(unsigned mode, unsigned i) {
    return (mode & 2u) ? i % RLP_EXPERTS : i / RLP_TILES_IN_TRACE_ROUTE;
}
static inline unsigned rlp_tile(unsigned mode, unsigned i) {
    return (mode & 2u) ? i / RLP_EXPERTS : i % RLP_TILES_IN_TRACE_ROUTE;
}
static inline unsigned rlp_index(unsigned route, unsigned tile) {
    return route * RLP_TILES_PER_EXPERT + tile;
}
#endif
