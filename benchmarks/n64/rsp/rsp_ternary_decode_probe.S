#include <rsp_queue.inc>

# Standalone experimental 8-row x K=40 packed-ternary GEMV overlay.
# No production GEMV code or calibration overlay is modified.
# Both formats use codes w+1: -1=0, 0=1, +1=2.
# W is group-major: every 5 (base3) or 4 (2bit) columns, eight row bytes.
# The LUT maps each 5-trit byte to a packed 10-bit set of 2-bit digits.
#
# This is a direct, intentionally simple RSP decode baseline. Scalar stores
# build each eight-lane vector before VLT/VMRG/VGE/VMRG/VADD/VSUB.
# No claim of an optimal kernel, nor of intrinsic RSP-cycle measurement.

#define TP_W     (%lo(TP_STATE) + 0x000)
#define TP_ACT   (%lo(TP_STATE) + 0x080)
#define TP_STAGE (%lo(TP_STATE) + 0x100)
#define TP_OUT   (%lo(TP_STATE) + 0x120)
#define TP_CONST (%lo(TP_CONST_DATA))
#define TP_LUT   (%lo(TP_BASE3_TABLE))

    .set noreorder
    .set at

    .data
RSPQ_BeginOverlayHeader
    RSPQ_DefineCommand TernCmd_Preload, 12
    RSPQ_DefineCommand TernCmd_Compute, 8
    RSPQ_DefineCommand TernCmd_Store, 8
RSPQ_EndOverlayHeader

RSPQ_BeginSavedState
    .align 4
TP_STATE: .ds.b 0x140
RSPQ_EndSavedState

    .align 4
TP_CONST_DATA:
    .half 1,1,1,1,1,1,1,1

    .align 4
TP_BASE3_TABLE:
#include "ternary_base3_table.inc"

    .text

TernCmd_Preload:
    # a0 physical weight address; a1 activation address; a2 weight bytes=64|80
    move s7, ra
    move s0, a0
    li   s4, TP_W
    addiu t0, a2, -1
    move t1, zero
    jal  DMAIn
    nop
    move s0, a1
    li   s4, TP_ACT
    li   t0, 79
    move t1, zero
    jal  DMAIn
    nop
    move ra, s7
    jr   ra
    nop

TernCmd_Compute:
    # a0 low 16 = repeat count, high bits encode RSPQ command/overlay.
    # a1 mode: 0=5trit-base3, 1=2bit. Repeats=0 gives empty control.
    andi s6, a0, 0xFFFF
    beqz s6, .Ldone
    move s5, a1
    li s2, 5
    li s3, 8
    beqz s5, .Lsetup
    nop
    li s2, 4
    li s3, 10
.Lsetup:
    li t0, TP_CONST
    lqv $v01, 0, 0, t0
    vxor $v00, $v00, $v00
    ctc2 zero, COP2_CTRL_VCO

.Lrepeat:
    vxor $v07, $v07, $v07
    li t4, TP_W
    li t5, TP_ACT
    move t7, s3

.Lgroup:
    move t9, zero              # column within current group
    move t0, zero              # 2-bit shift per column

.Lcolumn:
    li t8, TP_STAGE
    move t2, t4                # next row byte, group-major
    li t1, 8

.Lrow:
    lbu t3, 0(t2)
    bnez s5, .Ltwo_bit
    nop
    # Base3 byte index: LUT[byte] -> 5 x 2-bit (w+1) codes.
    sll t3, t3, 1
    li t6, TP_LUT
    addu t3, t3, t6
    lhu t3, 0(t3)
.Ltwo_bit:
    srlv t3, t3, t0
    andi t3, t3, 3
    addiu t3, t3, -1            # signed ternary weight
    sh t3, 0(t8)
    addiu t8, t8, 2
    addiu t2, t2, 1
    addiu t1, t1, -1
    bnez t1, .Lrow
    nop

    li t8, TP_STAGE
    lqv $v02, 0, 0, t8
    lh t6, 0(t5)               # input activation, [-127,+127]
    mtc2 t6, $v03.e0
    vor $v03, $v00, $v03.e0    # broadcast to all eight lanes

    vlt $v04, $v02, $v00
    vmrg $v05, $v03, $v00      # negative lanes
    vge $v04, $v02, $v01
    vmrg $v06, $v03, $v00      # positive lanes
    vadd $v07, $v07, $v06
    vsub $v07, $v07, $v05

    addiu t5, t5, 2
    addiu t0, t0, 2
    addiu t9, t9, 1
    bne t9, s2, .Lcolumn
    nop
    addiu t4, t4, 8
    addiu t7, t7, -1
    bnez t7, .Lgroup
    nop

    addiu s6, s6, -1
    bnez s6, .Lrepeat
    nop

    li t8, TP_OUT
    sqv $v07, 0, 0, t8
.Ldone:
    jr ra
    nop

TernCmd_Store:
    move s0, a0
    li s4, TP_OUT
    li t0, 15                  # output 8 x signed int16
    move t1, zero
    j DMAOut
    nop
