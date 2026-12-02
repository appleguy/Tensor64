# Shared body of the Pebble-25M RSP tile GEMV v2 overlays.
#
# Included by rsp_pebble_tile_v2_b{4,5,6}.S with:
#   PB_BB     bytes per 8-row block (272, 336, 400)
#   PB_ENTRY  validated kernel entry label (.Lentry4v2, .Lentry5v2, .Lentry6v2)
#   PB_CMD    RSPQ command name
#   PB_INC    generated kernel slice (terminal `break` -> `jr ra; nop`)
#
# One command runs one matrix slice: ngroups 64-column groups x nblocks 8-row
# blocks.  Per group it DMAs that group's blocks and its 224 B coefficient
# table into DMEM, runs the validated kernel over the group's blocks, then
# DMAs the group's split lo/hi int32 planes out.  The 32 B scratch the kernel
# accumulates into (a3-32) is re-zeroed per group so groups do not contaminate
# each other.
#
# Command payload (24 B: 4 B header + 5 words).  RSPQ folds the FIRST
# argument into the command header word (rspq_write_arg: first_word |= value),
# so the block base lives in the low 24 bits of the header at +0 and the
# remaining arguments start at +4:
#   +0  block base (RDRAM, physical24)   first block of group 0  (header word)
#   +4  nblocks per group
#   +8  ngroups
#   +12 coefficient table base (RDRAM)   ngroups * 224 B
#   +16 output base (RDRAM)              ngroups * nblocks * 32 B
#   +20 bits (4, 5 or 6; informational, the overlay is width-specific)
#
# DMEM: saved state 0x220..0x420 (PB_COEF 224 B, 32 B scratch, then
# nblocks*32 B of output planes, then 32 B of loop vars), block staging at
# PB_BLK 0x420.  nblocks <= 7 keeps the 6-bit staging (2800 B) inside DMEM.

#include <rsp_queue.inc>

/* TEMPORARY diagnostic: copy DMEM 0x200..0x420 to the caller's out base at the
 * end of the command so the test ROM can print where the kernel actually wrote. */
/* #define PB_DIAG_DMEM 1 -- off: the dumps overflow raw_out (448 B) */

#define PB_COEF     (%lo(PB_STATE)+0x000)
#define PB_OUT      (%lo(PB_STATE)+0x0E0)
#define PB_OUT0     (%lo(PB_STATE)+0x100)
#define PB_VARS     (%lo(PB_STATE)+0x1E0)
#define PB_BLK      0x420
#define PB_CMD_SIZE 24   /* total bytes incl. header; arg0 lives in the header */

.data
RSPQ_BeginOverlayHeader
 RSPQ_DefineCommand PB_CMD, PB_CMD_SIZE
RSPQ_EndOverlayHeader
RSPQ_BeginSavedState
 .align 4
PB_STATE: .ds.b 0x200
RSPQ_EndSavedState

.text
.set noreorder

# s1 running block base (RDRAM), s2 nblocks, s3 groups left, s5 running coef
# pointer (RDRAM), k1 running out base (RDRAM), k0 block stride per group,
# fp out stride per group, s7 return address.  The kernel owns s0-s7, t0-t9,
# a0-a3 and v0-v31, so the loop state is parked in PB_VARS across the call;
# k0, k1 and fp are untouched by the kernel.  gp is RSPQ's dmem buffer
# pointer and must survive.
PB_CMD:
    move s7, ra
    lw s1, CMD_ADDR(0, PB_CMD_SIZE)   /* header word: low 24 bits = block base */
    sll s1, s1, 8
    srl s1, s1, 8
    lw s2, CMD_ADDR(4, PB_CMD_SIZE)
    lw s3, CMD_ADDR(8, PB_CMD_SIZE)
    lw s5, CMD_ADDR(12, PB_CMD_SIZE)
    lw k1, CMD_ADDR(16, PB_CMD_SIZE)

    sll fp, s2, 5              /* nblocks * 32 B out per group */

#ifdef PB_DIAG_DMEM
    /* TEMP: magic at the tail of the coef buffer (0x2F0) proves this entry
     * body executed; the entry dump also carries the overlay header (0x200). */
    li t0, 0x2F0
    li t1, 0xDEADBEEF
    sw t1, 0(t0)

    move s0, k1                /* s0 = RDRAM, s4 = DMEM (rsp_dma.inc) */
    li s4, 0x200
    li t0, 543
    li t1, 0
    jal DMAOut
    nop
#endif
#if PB_BB == 272
    sll t0, s2, 8
    sll t1, s2, 4
    addu k0, t0, t1
#elif PB_BB == 336
    sll t0, s2, 8
    sll t1, s2, 6
    addu k0, t0, t1
    sll t1, s2, 4
    addu k0, k0, t1
#elif PB_BB == 400
    sll t0, s2, 8
    sll t1, s2, 7
    addu k0, t0, t1
    sll t1, s2, 4
    addu k0, k0, t1
#else
#error unsupported PB_BB
#endif

.Lpb_group:
    /* stage this group's blocks: RDRAM -> DMEM (the kernel reads lpv/lqv) */
    move s0, s1
    li s4, PB_BLK
    move t0, k0
    addiu t0, -1
    li t1, 0
    jal DMAIn
    nop

    /* coefficient table: RDRAM -> DMEM */
    move s0, s5
    li s4, PB_COEF
    li t0, 223
    li t1, 0
    jal DMAIn
    nop
    addiu s5, s5, 224

    /* zero the 32 B scratch AND the nblocks output slots: the kernel adds
     * block k's result onto OUT0 + 32*k (pipelined, see its drain), so stale
     * slots from the previous group/command would be accumulated. */
    vxor $v00, $v00, $v00
    li t0, PB_OUT
    addiu t1, t0, 32
    addu t1, t1, fp
.Lpb_zero:
    sqv $v00, 0, 0, t0
    addiu t0, t0, 16
    bne t0, t1, .Lpb_zero
    nop

    /* park loop state; the kernel owns s0-s7 */
    li t0, PB_VARS
    sw s7, 0(t0)
    sw s1, 4(t0)
    sw s2, 8(t0)
    sw s3, 12(t0)
    sw s5, 16(t0)

    li a0, PB_BLK
    addu t9, a0, k0
    addiu t9, t9, -PB_BB
    li a1, PB_COEF
    li a3, PB_OUT0
    jal PB_ENTRY
    nop

    li t0, PB_VARS
    lw s7, 0(t0)
    lw s1, 4(t0)
    lw s2, 8(t0)
    lw s3, 12(t0)
    lw s5, 16(t0)

    move s0, k1                /* s0 = RDRAM, s4 = DMEM (rsp_dma.inc) */
    li s4, PB_OUT0             /* block 0 lands at OUT0, not the scratch */
    move t0, fp
    addiu t0, -1
    li t1, 0
    jal DMAOut
    nop
    addu k1, k1, fp
    addu s1, s1, k0
    addiu s3, s3, -1
    bnez s3, .Lpb_group
    nop

#ifdef PB_DIAG_DMEM
    /* TEMP: dump DMEM 0x200..0x420 after the group loop to raw_out+544. */
    addiu s0, k1, 544          /* s0 = RDRAM, s4 = DMEM */
    li s4, 0x200
    li t0, 543
    li t1, 0
    jal DMAOut
    nop
#endif

    jr s7
    nop

#include PB_INC
