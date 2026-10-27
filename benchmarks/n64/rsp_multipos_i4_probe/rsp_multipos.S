#include <rsp.inc>
.set noreorder
.set at
.text

/* Copied verbatim from kernels/rsp_scaled_i4.S. The probe deliberately keeps
 * the production nibble expansion while changing only its reuse schedule. */
.macro unpack_preloaded
    vand  $v00, $v03, $v24
    vand  $v04, $v07, $v24
    vand  $v08, $v11, $v24
    vand  $v12, $v15, $v24
    vmudl $v01, $v03, $v25
    vmudl $v05, $v07, $v25
    vmudl $v09, $v11, $v25
    vmudl $v13, $v15, $v25
    vand  $v01, $v01, $v24
    vand  $v05, $v05, $v24
    vand  $v09, $v09, $v24
    vand  $v13, $v13, $v24
    vmudl $v02, $v03, $v26
    vmudl $v06, $v07, $v26
    vmudl $v10, $v11, $v26
    vmudl $v14, $v15, $v26
    vand  $v02, $v02, $v24
    vand  $v06, $v06, $v24
    vand  $v10, $v10, $v24
    vand  $v14, $v14, $v24
    vmudl $v03, $v03, $v27
    vmudl $v07, $v07, $v27
    vmudl $v11, $v11, $v27
    vmudl $v15, $v15, $v27
.endm

.macro load_unpack
    lqv $v03, 0, 0x00, t8
    lqv $v07, 0, 0x10, t8
    lqv $v11, 0, 0x20, t8
    lqv $v15, 0, 0x30, t8
    unpack_preloaded
.endm

.macro dot_and_accumulate
    # One 16-column slice; v00-v15 remain live across all positions in reuse mode.
    sll t0, s5, 7
    sll t1, s4, 5
    addu t9, t0, t1
    lqv $v16, 0, 0x00, t9
    lqv $v17, 0, 0x10, t9
    sll t0, s5, 7
    sll t1, s3, 5
    addu t6, t0, t1
    addiu t6, 0x0800
    lqv $v18, 0, 0x00, t6
    lqv $v19, 0, 0x10, t6
    vmudh $v28, $v00, $v16.e0
    vmadh $v28, $v01, $v16.e1
    vmadh $v28, $v02, $v16.e2
    vmadh $v28, $v03, $v16.e3
    vmadh $v28, $v04, $v16.e4
    vmadh $v28, $v05, $v16.e5
    vmadh $v28, $v06, $v16.e6
    vmadh $v28, $v07, $v16.e7
    vmadh $v28, $v08, $v17.e0
    vmadh $v28, $v09, $v17.e1
    vmadh $v28, $v10, $v17.e2
    vmadh $v28, $v11, $v17.e3
    vmadh $v28, $v12, $v17.e4
    vmadh $v28, $v13, $v17.e5
    vmadh $v28, $v14, $v17.e6
    vmadh $v28, $v15, $v17.e7
    vsar $v29, COP2_ACC_MD
    vsar $v30, COP2_ACC_HI
    nop
    nop
    vaddc $v29, $v29, $v18
    vadd  $v30, $v30, $v19
    addiu t0, 16
    addiu t1, 16
    sqv $v29, 0, 0x00, t6
    sqv $v30, 0, 0x10, t6
.endm

.globl _start
_start:
    lw s1, 0x0f00(zero)       # positions M = 1, 2, 4, or 8
    lw s0, 0x0f04(zero)       # repeated 32x64 tiles
    lw s2, 0x0f08(zero)       # 0: decode per position; 1: share decode
    li t0, 0x0d00
    lqv $v24, 0, 0x00, t0
    lqv $v25, 0, 0x10, t0
    lqv $v26, 0, 0x20, t0
    lqv $v27, 0, 0x30, t0
    ctc2 zero, COP2_CTRL_VCO

.Lrepeat:
    # The output planes hold raw unsigned-nibble dots until the last chunk.
    # Clear M * 128 bytes once per tile so every repetition is independent.
    vxor $v31, $v31, $v31
    li t0, 0x0800
    sll t1, s1, 3
.Lzero_output:
    sqv $v31, 0, 0x00, t0
    addiu t0, 16
    addiu t1, -1
    bnez t1, .Lzero_output
    nop

    li s3, 0                  # row groups of eight
.Lrow_group:
    sll t0, s3, 8
    addiu t8, t0, 0x0400      # 256 packed bytes per eight-row group
    li s4, 0                  # four 16-column slices
.Lcolumn_slice:
    beqz s2, .Lcontrol_positions
    nop
    load_unpack                # one decode shared by all M activations
    li s5, 0
.Lreuse_position:
    dot_and_accumulate
    addiu s5, 1
    bne s5, s1, .Lreuse_position
    nop
    b .Lslice_done
    nop
.Lcontrol_positions:
    li s5, 0
.Lcontrol_position:
    load_unpack                # control repeats the decode for every position
    dot_and_accumulate
    addiu s5, 1
    bne s5, s1, .Lcontrol_position
    nop
.Lslice_done:
    addiu t8, 64
    addiu s4, 1
    slti t0, s4, 4
    bnez t0, .Lcolumn_slice
    nop

    # Apply the signed-nibble zero-point correction and Q0.15 scale.
    # The output stays in low/high 16-bit planes, matching ScaledGemv_Batch.
    li s5, 0
.Lfinish_position:
    sll t0, s5, 7
    sll t1, s3, 5
    addu t6, t0, t1
    addiu t6, 0x0800
    lqv $v29, 0, 0x00, t6
    lqv $v30, 0, 0x10, t6
    sll t0, s5, 2
    addiu t1, t0, 0x0c00
    lw t2, 0(t1)
    sll t2, t2, 3
    sra t3, t2, 16
    mtc2 t2, $v08.e0
    mtc2 t3, $v09.e0
    vsubc $v29, $v29, $v08.e0
    vsub  $v30, $v30, $v09.e0
    sll t0, s3, 1
    addiu t1, t0, 0x0c40
    lhu t7, 0(t1)
    andi t0, t7, 511
    sll t0, t0, 7
    mtc2 t0, $v01.e0
    srl t7, t7, 9
    mtc2 t7, $v02.e0
    vmudl $v28, $v29, $v01.e0
    vmadm $v28, $v30, $v01.e0
    vmadn $v28, $v29, $v02.e0
    vmadh $v28, $v30, $v02.e0
    vsar $v12, COP2_ACC_LO
    vsar $v14, COP2_ACC_MD
    sll t0, s5, 7
    sll t1, s3, 5
    addu t6, t0, t1
    addiu t6, 0x0800
    sqv $v12, 0, 0x00, t6
    sqv $v14, 0, 0x10, t6
    addiu s5, 1
    bne s5, s1, .Lfinish_position
    nop

    addiu s3, 1
    slti t0, s3, 4
    bnez t0, .Lrow_group
    nop
    addiu s0, -1
    bnez s0, .Lrepeat
    nop
    break
    nop

.data
.align 3
.word 0, 0
