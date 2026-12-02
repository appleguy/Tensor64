# Pebble-25M RSP tile GEMV v2 overlay: 6-bit blocks (400 B per 8-row block).
# The kernel body is the validated benchmarks/n64/rsp/pebble_tile_gemv_v2.S
# entry .Lentry6v2, sliced at build time by extract_v2_slice.py.
#define PB_BITS 6
#define PB_BB 400
#define PB_ENTRY .Lentry6v2
#define PB_CMD Pebble_Tile_GEMV_V2_B6
#define PB_INC "pebble_tile_gemv_v2_b6_rspq.inc"
#include "rsp_pebble_tile_v2_body.inc"
