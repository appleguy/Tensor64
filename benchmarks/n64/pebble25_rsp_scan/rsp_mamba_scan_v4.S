# Pebble-25M RSP Mamba2 scan v4 overlay (mode-3 fixed point).
#
# One command runs one attention-style head: 64 state rows of the scan, each
# 128 elements (hd = 64, d_state = 128). The state head is stored planar per
# row in RDRAM (lo16 plane 256 B, then hi16 plane 256 B) exactly as the
# rsplib block reads and writes it.
#
# Command payload (12 B; RSPQ folds the first argument into the header):
#   +0  state base (RDRAM, physical24)  64 rows x 512 B (header word)
#   +4  Bq base    (RDRAM, physical24)  64 rows x 256 B
#   +8  aux base   (RDRAM, physical24)  Cq 256 B, rc 512 B, dots 512 B,
#                                       broadcast constants 64 B at +1280
#
# DMEM:
#   0x220 Cq 256 B          0x320 constants 64 B
#   0x360 state 4 rows      0xB60 Bq 4 rows
#   0xF60 rc 4 rows         0xF80 dots 4 rows
#
# The kernel contract (../rsplib/kernels/mamba_scan_v4.inc) is one row per
# call; this driver stages four rows per DMA chunk, sixteen chunks per head.
# The kernel keeps s0-s7, k0 and k1, so the chunk cursors live there.

#include <rsp_queue.inc>

#define SCAN_CQ      0x220
#define SCAN_K       0x320
#define SCAN_ST      0x360
#define SCAN_BQ      0xB60
#define SCAN_RC      0xF60
#define SCAN_DOT     0xF80
#define SCAN_ST_BYTES 2048
#define SCAN_BQ_BYTES 1024
#define SCAN_CHUNKS  16
#define SCAN_RC_OFF  256
#define SCAN_DOT_OFF 768
#define SCAN_AUXK    1280
#define SCAN_CMD     Pebble_Mamba_Scan_V4

.data
RSPQ_BeginOverlayHeader
 RSPQ_DefineCommand SCAN_CMD, 12
RSPQ_EndOverlayHeader
RSPQ_BeginSavedState
 .align 4
SCAN_STATE: .ds.b 0x40
RSPQ_EndSavedState

.text
.set noreorder
SCAN_CMD:
#if PEBBLE_RSP_WORK_SKIP
    jr   ra
    nop
#endif
    move s7, ra
    sll  s1, a0, 8
    srl  s1, s1, 8            /* state base (low 24 bits of the header) */
    move s3, a1               /* Bq base */
    move s5, a2               /* aux base */

    /* Cq: aux+0, 256 B -> 0x220 */
    move s0, s5
    li   s4, SCAN_CQ
    li   t0, 255
    li   t1, 0
    jal  DMAIn
    nop

    /* broadcast constants: aux+1280, 64 B -> 0x320 */
    addiu s0, s5, SCAN_AUXK
    li   s4, SCAN_K
    li   t0, 63
    li   t1, 0
    jal  DMAIn
    nop

    addiu s6, s5, SCAN_RC_OFF /* rc cursor */
    addiu s2, s5, SCAN_DOT_OFF/* dots cursor */
    li   k0, SCAN_CHUNKS

.Lscan_chunk:
    move s0, s1
    li   s4, SCAN_ST
    li   t0, SCAN_ST_BYTES-1
    li   t1, 0
    jal  DMAIn
    nop

    move s0, s3
    li   s4, SCAN_BQ
    li   t0, SCAN_BQ_BYTES-1
    li   t1, 0
    jal  DMAIn
    nop

    move s0, s6
    li   s4, SCAN_RC
    li   t0, 31
    li   t1, 0
    jal  DMAIn
    nop

    li   k1, 0
.Lscan_row:
    sll  t0, k1, 9
    li   a0, SCAN_ST
    addu a0, a0, t0
    sll  t0, k1, 8
    li   a1, SCAN_BQ
    addu a1, a1, t0
    li   a2, SCAN_CQ
    sll  t0, k1, 3
    li   a3, SCAN_RC
    addu a3, a3, t0
    li   v0, SCAN_DOT
    addu v0, v0, t0
    li   t5, SCAN_K
    jal  rsplib_mamba_scan_v4_row
    nop
    addiu k1, k1, 1
    li   t0, 4
    bne  k1, t0, .Lscan_row
    nop

    /* dots first, then the updated state */
    move s0, s2
    li   s4, SCAN_DOT
    li   t0, 31
    li   t1, 0
    jal  DMAOut
    nop

    move s0, s1
    li   s4, SCAN_ST
    li   t0, SCAN_ST_BYTES-1
    li   t1, 0
    jal  DMAOut
    nop

    addiu s1, s1, SCAN_ST_BYTES
    addiu s3, s3, SCAN_BQ_BYTES
    addiu s6, s6, 32
    addiu s2, s2, 32
    addiu k0, k0, -1
    bnez k0, .Lscan_chunk
    nop

    jr   s7
    nop

#include "../rsplib/kernels/mamba_scan_v4.inc"
