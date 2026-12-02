# Pebble-25M RSP tile GEMV v2 overlay: 4-bit blocks (272 B per 8-row block).
# The kernel body is the validated benchmarks/n64/rsp/pebble_tile_gemv_v2.S
# entry .Lentry4v2, sliced at build time by extract_v2_slice.py.
#define PB_BITS 4
#define PB_BB 272
#define PB_ENTRY .Lentry4v2
#define PB_CMD Pebble_Tile_GEMV_V2_B4
#define PB_INC "pebble_tile_gemv_v2_b4_rspq.inc"
#include "rsp_pebble_tile_v2_body.inc"
