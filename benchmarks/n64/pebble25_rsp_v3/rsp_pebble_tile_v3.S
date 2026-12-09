# Pebble-25M RSP tile GEMV v3 overlay: group-major six-bit records
# (T64TIL03 416 B, or T64TIL04 400 B with PEBBLE_TIL04=1).
#
# One command runs one 64-column group, chunked at six records per DMEM batch.
# Each plane is run on the current chunk. Wide builds use three wider planes
# and fuse exact 32-bit integer dots in DMEM; the CPU still applies FP32 scales.
#
# Command payload (16 B: 4 B header + 3 words).  RSPQ folds the FIRST argument
# into the command header word, so the record base lives in the low 24 bits of
# the header at +0; the remaining arguments are prefetched into a1-a3:
#   +0  record base (RDRAM, physical24)  first record of the group (header)
#   +4  nblocks                          records in the group
#   +8  out base (RDRAM, physical24)     nblocks * PB3_OUT_REC bytes
#   +12 x16 base (RDRAM, physical24)     4 (wide: 3) planes x 64 BE int16
#
# Wide ABI: three activation planes and output as eight signed high halfwords
# followed by eight unsigned low halfwords. See pb3_wide_kernel.inc.
#
# DMEM: x16 at 0x220, six records at 0x420. Staging width is 384
# (dot only) or the full record (scale tails) with the RDRAM pitch equal.
# Maximum layout ends at 0xF60, after six 64-byte outputs at 0xDE0.
#
# Kernel contract: a0 first code block, t9 last code block, a1 x16 plane,
# a3 out-64; it clobbers t0-t9, a0-a3 and v0-v31 but keeps gp, k0, k1, fp and
# s0-s7, so the chunk loop parks its state there.

#include <rsp_queue.inc>

#ifndef PEBBLE_TIL04
#define PEBBLE_TIL04 0
#endif
#ifndef PEBBLE_EXACT_FIT
#define PEBBLE_EXACT_FIT 0
#endif
#ifndef PEBBLE_SCALES_RESIDENT
#define PEBBLE_SCALES_RESIDENT 0
#endif
#ifndef PEBBLE_W5
#define PEBBLE_W5 0
#endif
#if PEBBLE_W5
#define PB3_WIDE_ENTRY      .Lentry5wide
#define PB3_WIDE_TAIL_ENTRY .Lentry5wide_tail
#else
#define PB3_WIDE_ENTRY      .Lentry6wide
#define PB3_WIDE_TAIL_ENTRY .Lentry6wide_tail
#endif
#if PEBBLE_D2 && !PEBBLE_EXACT_FIT
#error The two-digit commands follow the exact-fit command ids
#endif
#define PB3_X16      0x220
#define PB3_BLK      0x420
#define PB3_MAXB     6
#if PEBBLE_W5
#define PB3_REC      320   /* five-bit code-only record; scales in RDRAM */
#elif PEBBLE_SCALES_RESIDENT
#define PB3_REC      384   /* code-only record; scales live in RDRAM */
#elif PEBBLE_TIL04
#define PB3_REC      400
#else
#define PB3_REC      416
#endif
#if PEBBLE_SCALE_DMA && !PEBBLE_WIDE
#error Scale relay needs the wide output ABI
#endif
#if PEBBLE_SCALES_RESIDENT
#define PB3_STAGE_REC PB3_REC
#define PB3_OUT       0xD20
#elif PEBBLE_SCALE_DMA
#define PB3_STAGE_REC PB3_REC
#define PB3_OUT       0xDE0
#else
#define PB3_STAGE_REC 384
#define PB3_OUT       0xD20
#endif
#if PEBBLE_WIDE
#define PB3_X_BYTES   384
#else
#define PB3_X_BYTES   512
#endif
#if PEBBLE_WIDE && (!PEBBLE_SCALE_DMA || PEBBLE_SCALES_RESIDENT)
#define PB3_OUT_SH    5
#else
#define PB3_OUT_SH    6
#endif
#define PB3_OUT_REC   (1 << PB3_OUT_SH)
#define PB3_CMD_SIZE 16
#define PB3_CMD      Pebble_Tile_GEMV_V3
#if PEBBLE_EXACT_FIT
/* 24-plane tail record: 192 B code + 16 B scales (code-only with residency). */
#if PEBBLE_SCALES_RESIDENT
#define PB3_TAIL_REC   192
#else
#define PB3_TAIL_REC   208
#endif
#define PB3_TAIL_CODE  192
#if PEBBLE_SCALE_DMA && !PEBBLE_SCALES_RESIDENT
#define PB3_TAIL_STAGE_REC PB3_TAIL_REC
#else
#define PB3_TAIL_STAGE_REC PB3_TAIL_CODE
#endif
#if !PEBBLE_WIDE
#error Exact-fit tail needs the wide output ABI
#endif
#define PB3_TAIL_CMD Pebble_Tile_GEMV_V3_TAIL
#endif
#if PEBBLE_D2
/* Two-digit commands: same staging, the final activation pass is skipped.
 * N = h*8192 + m*64 for the tensors the CPU selected. */
#define PB3_2D_CMD      Pebble_Tile_GEMV_V3_2D
#define PB3_TAIL_2D_CMD Pebble_Tile_GEMV_V3_TAIL_2D
#endif

.data
RSPQ_BeginOverlayHeader
 RSPQ_DefineCommand PB3_CMD, PB3_CMD_SIZE
#if PEBBLE_EXACT_FIT
 RSPQ_DefineCommand PB3_TAIL_CMD, PB3_CMD_SIZE
#endif
#if PEBBLE_D2
 RSPQ_DefineCommand PB3_2D_CMD, PB3_CMD_SIZE
#if PEBBLE_EXACT_FIT
 RSPQ_DefineCommand PB3_TAIL_2D_CMD, PB3_CMD_SIZE
#endif
#endif
RSPQ_EndOverlayHeader
RSPQ_BeginSavedState
 .align 4
PB3_STATE: .ds.b 0x200
RSPQ_EndSavedState

.text
.set noreorder
    veVectorElements          /* define VE_0..VE_7 for the e() element syntax */

PB3_CMD:
#if PEBBLE_D2
    li   s6, 3
.Lpb3_full_body:
#endif
    move s7, ra
    sll  s1, a0, 8
    srl  s1, s1, 8            /* record base (low 24 bits of the header) */
    move s3, a1               /* records left */
    move k1, a2               /* out base (RDRAM) */
    move s5, a3               /* x16 base (RDRAM) */

    /* activation packet, RDRAM -> DMEM 0x220, once per group */
    move s0, s5
    li   s4, PB3_X16
    li   t0, PB3_X_BYTES-1
    li   t1, 0
    jal  DMAIn
    nop

.Lpb3_chunk:
    li   k0, PB3_MAXB
    sltu t0, s3, k0
    beqz t0, .Lpb3_have
    nop
    move k0, s3
.Lpb3_have:
    /* stage k0 records: width PB3_STAGE_REC, height k0, pitch PB3_REC */
    move s0, s1
    li   s4, PB3_BLK
    addiu t0, k0, -1
    sll  t0, t0, 12
    ori  t0, t0, PB3_STAGE_REC-1
    li   t1, PB3_REC
    jal  DMAIn
    nop

    /* fp = DMEM address of this chunk's last code block */
#if PEBBLE_W5
    sll  t0, k0, 8
    sll  t1, k0, 6
    addu t0, t0, t1           /* k0 * 320 */
#else
    sll  t0, k0, 8
    sll  t1, k0, 7
    addu t0, t0, t1           /* k0 * 384 */
#if PEBBLE_SCALE_DMA && !PEBBLE_SCALES_RESIDENT
#if PEBBLE_TIL04
    sll  t1, k0, 4
#else
    sll  t1, k0, 5
#endif
    addu t0, t0, t1           /* k0 * PB3_REC */
#endif
#endif
    li   fp, PB3_BLK - PB3_STAGE_REC
    addu fp, fp, t0

#if PEBBLE_WIDE
    li   a0, PB3_BLK
    li   a1, PB3_X16
    li   a2, 0                /* first digit, shift 13 */
    move t9, fp
    jal  PB3_WIDE_ENTRY
    li   a3, PB3_OUT - PB3_OUT_REC

    li   a0, PB3_BLK
    li   a1, PB3_X16 + 128
    li   a2, 1                /* second digit, shift 6 */
    move t9, fp
    jal  PB3_WIDE_ENTRY
    li   a3, PB3_OUT - PB3_OUT_REC

#if PEBBLE_D2
    addiu t0, s6, -2
    beqz t0, .Lpb3_full_dots
    nop
#endif
    li   a0, PB3_BLK
    li   a1, PB3_X16 + 256
    li   a2, 2                /* final digit, no shift */
    move t9, fp
    jal  PB3_WIDE_ENTRY
    li   a3, PB3_OUT - PB3_OUT_REC
#if PEBBLE_D2
.Lpb3_full_dots:
#endif
#else
    li   a0, PB3_BLK
    li   a1, PB3_X16 + 0
    move t9, fp
    li   a3, PB3_OUT - 64 + 0
    jal  .Lentry6v3
    nop

    li   a0, PB3_BLK
    li   a1, PB3_X16 + 128
    move t9, fp
    li   a3, PB3_OUT - 64 + 16
    jal  .Lentry6v3
    nop

    li   a0, PB3_BLK
    li   a1, PB3_X16 + 256
    move t9, fp
    li   a3, PB3_OUT - 64 + 32
    jal  .Lentry6v3
    nop

    li   a0, PB3_BLK
    li   a1, PB3_X16 + 384
    move t9, fp
    li   a3, PB3_OUT - 64 + 48
    jal  .Lentry6v3
    nop

#endif
    /* This chunk's dots: DMEM -> RDRAM. */
    move s0, k1
    li   s4, PB3_OUT
    sll  t0, k0, PB3_OUT_SH
    addiu t0, t0, -1
    li   t1, 0
    jal  DMAOut
    nop

#if PEBBLE_W5
    sll  t0, k0, 8
    sll  t1, k0, 6
    addu t0, t0, t1           /* k0 * 320 */
#else
    sll  t0, k0, 8
    sll  t1, k0, 7
    addu t0, t0, t1
#if !PEBBLE_SCALES_RESIDENT
#if PEBBLE_TIL04
    sll  t1, k0, 4
#else
    sll  t1, k0, 5
#endif
    addu t0, t0, t1           /* k0 * PB3_REC */
#endif
#endif
    addu s1, s1, t0
    sll  t0, k0, PB3_OUT_SH
    addu k1, k1, t0
    subu s3, s3, k0
    bnez s3, .Lpb3_chunk
    nop
    jr   s7
    nop

#if PEBBLE_D2
PB3_2D_CMD:
    li   s6, 2
    j    .Lpb3_full_body
    nop
#endif

#if PEBBLE_EXACT_FIT
/* Exact-fit tail group: same dispatch as PB3_CMD with 208-byte records
 * (24 planes + FP16 scales) and the tail kernel entry. */
PB3_TAIL_CMD:
#if PEBBLE_D2
    li   s6, 3
.Lpb3_tail_body:
#endif
    move s7, ra
    sll  s1, a0, 8
    srl  s1, s1, 8            /* record base (low 24 bits of the header) */
    move s3, a1               /* records left */
    move k1, a2               /* out base (RDRAM) */
    move s5, a3               /* x16 base (RDRAM) */

    move s0, s5
    li   s4, PB3_X16
    li   t0, PB3_X_BYTES-1
    li   t1, 0
    jal  DMAIn
    nop

.Lpb3_tail_chunk:
    li   k0, PB3_MAXB
    sltu t0, s3, k0
    beqz t0, .Lpb3_tail_have
    nop
    move k0, s3
.Lpb3_tail_have:
    /* stage k0 tail records: width PB3_TAIL_STAGE_REC, pitch 208 */
    move s0, s1
    li   s4, PB3_BLK
    addiu t0, k0, -1
    sll  t0, t0, 12
    ori  t0, t0, PB3_TAIL_STAGE_REC-1
    li   t1, PB3_TAIL_REC
    jal  DMAIn
    nop

    /* fp = DMEM address of this chunk's last tail record.  DMEM rows are
     * linear at the staging width; the 208 pitch only applies in RDRAM. */
    sll  t0, k0, 7
    sll  t1, k0, 6
    addu t0, t0, t1           /* k0 * 192 */
#if PEBBLE_SCALE_DMA && !PEBBLE_SCALES_RESIDENT
    sll  t1, k0, 4
    addu t0, t0, t1           /* k0 * 208 */
#endif
    li   fp, PB3_BLK - PB3_TAIL_STAGE_REC
    addu fp, fp, t0

    li   a0, PB3_BLK
    li   a1, PB3_X16
    li   a2, 0
    move t9, fp
    jal  PB3_WIDE_TAIL_ENTRY
    li   a3, PB3_OUT - PB3_OUT_REC

    li   a0, PB3_BLK
    li   a1, PB3_X16 + 128
    li   a2, 1
    move t9, fp
    jal  PB3_WIDE_TAIL_ENTRY
    li   a3, PB3_OUT - PB3_OUT_REC

#if PEBBLE_D2
    addiu t0, s6, -2
    beqz t0, .Lpb3_tail_dots
    nop
#endif
    li   a0, PB3_BLK
    li   a1, PB3_X16 + 256
    li   a2, 2
    move t9, fp
    jal  PB3_WIDE_TAIL_ENTRY
    li   a3, PB3_OUT - PB3_OUT_REC
#if PEBBLE_D2
.Lpb3_tail_dots:
#endif

    move s0, k1
    li   s4, PB3_OUT
    sll  t0, k0, PB3_OUT_SH
    addiu t0, t0, -1
    li   t1, 0
    jal  DMAOut
    nop

    sll  t0, k0, 7
    sll  t1, k0, 6
    addu t0, t0, t1
#if !PEBBLE_SCALES_RESIDENT
    sll  t1, k0, 4
    addu t0, t0, t1           /* k0 * 208: RDRAM source pitch */
#endif
    addu s1, s1, t0
    sll  t0, k0, PB3_OUT_SH
    addu k1, k1, t0
    subu s3, s3, k0
    bnez s3, .Lpb3_tail_chunk
    nop
    jr   s7
    nop

#if PEBBLE_D2
PB3_TAIL_2D_CMD:
    li   s6, 2
    j    .Lpb3_tail_body
    nop
#endif
#endif

#if PEBBLE_WIDE
#include "pb3_wide_kernel.inc"
#else
#include "pb3_kernel.inc"
#endif
