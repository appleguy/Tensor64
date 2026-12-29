/* Position-independent preparation task. Run at IMEM 0x800, leave the
 * projector below it intact. DMEM [0,c00) raw FP32, compacted in place.
 * c00 parameters, c20 constants, c40 shifts, c60 Q8 descriptors, d20
 * indices, d30 sums, d50..daf Q8 flags. Leave fa0 constants resident. */
#include <rsp.inc>
.set noreorder
.set noat
.text
.globl _start

/* Load high and low halfwords of eight consecutive or alternate floats. */
.macro inputs stride
    lsv $v00,  0, 0, a0
    lsv $v01,  0, 2, a0
    lsv $v00,  2, \stride, a0
    lsv $v01,  2, \stride+2, a0
    lsv $v00,  4, 2*\stride, a0
    lsv $v01,  4, 2*\stride+2, a0
    lsv $v00,  6, 3*\stride, a0
    lsv $v01,  6, 3*\stride+2, a0
    lsv $v00,  8, 4*\stride, a0
    lsv $v01,  8, 4*\stride+2, a0
    lsv $v00, 10, 5*\stride, a0
    lsv $v01, 10, 5*\stride+2, a0
    lsv $v00, 12, 6*\stride, a0
    lsv $v01, 12, 6*\stride+2, a0
    lsv $v00, 14, 7*\stride, a0
    lsv $v01, 14, 7*\stride+2, a0
.endm

.macro sum8
    vadd $v24, $v24, $v24.q1
    vadd $v24, $v24, $v24.h2
    vadd $v24, $v24, $v24.e4
.endm
_start:
    ori s2, zero, 0xc00
    lqv $v31, 0, 32, s2
    lqv $v27, 0, 48, s2
    lhu s3, 24(s2)
    lhu s4, 26(s2)
    move s0, zero
    move s1, zero
    ori t9, zero, 0xd20
    vxor $v30, $v30, $v30
    vadd $v25, $v30, $v30
    vor $v26, $v30, $v31.e1
    vor $v25, $v30, $v31.e4
    lhu t8, 28(s2)
    beqz t8, .Lslab
    nop
    addiu s2, s2, 96
.Lslab:
    ldv $v28, 0, 0, s2
    ori s5, zero, 0xd30
    ori s6, zero, 16
    beqz t8, .Lblock
    vxor $v24, $v24, $v24
    ori s6, zero, 4
.Lblock:
    move s7, zero
    move a0, s0
.Linput:
    bnez s4, .Lpair
    nop
    inputs 4
    b .Lquant
    nop
.Lpair:
    inputs 8
.Lquant:
    /* P = unsigned 24 x 24 mantissa product. Scaled magnitude =
     * P * 2^s / 2^48, s = exp_x + exp_inv - 252. s<0 always rounds
     * to zero. s <= 8 for affine codes, <= 12 for Q8/A12. */
    vand $v02, $v00, $v31.e2
    vand $v03, $v00, $v31.e0
    vxor $v05, $v00, $v28.e3
    vmudl $v04, $v02, $v31.e3
    vor $v03, $v03, $v31.e1
    vor $v05, $v05, $v31.e4
    vadd $v04, $v04, $v28.e2
    vge $v04, $v04, $v27.e3
    vadd $v04, $v04, $v04
    vadd $v04, $v04, $v27.e4
    vmudn $v09, $v01, $v28.e1
    vmudl $v07, $v01, $v28.e1
    vmadn $v07, $v01, $v28.e0
    vmadm $v07, $v03, $v28.e1
    vmadh $v07, $v03, $v28.e0
    sqv $v04, 0, 0, t9
    vsar $v10, COP2_ACC_MD
    vsar $v11, COP2_ACC_LO
    lhu t0, 0(t9)
    lhu t1, 2(t9)
    lhu t2, 4(t9)
    lhu t3, 6(t9)
    lhu t4, 8(t9)
    lhu t5, 10(t9)
    lhu t6, 12(t9)
    lhu t7, 14(t9)
    bnez t8, .Lvalue
    nop

    /* Hi:mid:lo = P. Integer half thresholds are multiples of 2^32
     * and have even binary32 significands. Round into such an exact
     * boundary from either side within half an FP32 ulp (D=64 or 128
     * mid units). Outside this window only a sticky bit is needed. */
    vlt $v12, $v10, $v30
    vmrg $v12, $v26, $v31.e6
    vxor $v13, $v10, $v31.e5
    lsv $v06, 0, 0, t0
    lsv $v06, 2, 0, t1
    vaddc $v14, $v11, $v12
    vadd $v13, $v13, $v30
    lsv $v06, 4, 0, t2
    lsv $v06, 6, 0, t3
    vne $v16, $v09, $v30
    vmrg $v16, $v25, $v30
    lsv $v06, 8, 0, t4
    vadd $v12, $v12, $v12
    lsv $v06, 10, 0, t5
    vxor $v13, $v13, $v31.e5
    vsub $v16, $v12, $v16
    lsv $v06, 12, 0, t6
    lsv $v06, 14, 0, t7
    vnor $v16, $v16, $v30
    vaddc $v16, $v16, $v14
    vadd $v16, $v30, $v30

    /* Hi' * 2^s gives integer:frac. Round integer with a bias of
     * 0x7fff + (sticky | odd). Apply sign after both RNE decisions. */
    vmudn $v17, $v13, $v06
    vsar $v18, COP2_ACC_MD
    vand $v19, $v18, $v31.e4
    vor $v16, $v16, $v19
    vaddc $v19, $v16, $v31.e7
    vaddc $v19, $v19, $v17
    vadd $v18, $v18, $v30
    vabs $v20, $v05, $v18
    bnez s7, .Lfinish16
    addiu s7, s7, 1
    vor $v21, $v20, $v30
    bnez s4, .Linput
    addiu a0, s0, 4
    b .Linput
    addiu a0, s0, 32

.Lfinish16:
    vadd $v23, $v21, $v20
    beqz s4, .Lq6
    addiu s0, s0, 64
    /* Q4: y, 16*x-y and one signed sum per 32. */
    vmudn $v22, $v21, $v27.e2
    vadd $v24, $v24, $v23
    andi t0, s6, 1
    vsub $v22, $v22, $v20
    sqv $v20, 0, 0, s1
    sqv $v22, 0, 16, s1
    beqz t0, .Lnext
    addiu s1, s1, 32
    sum8
    ssv $v24, 0, 0, s5
    addiu s5, s5, 2
    b .Lnext
    vxor $v24, $v24, $v24
.Lq6:
    /* Q6: signed byte codes and -4 times each sum of 16. */
    vmudn $v22, $v21, $v27.e0
    vmudn $v23, $v20, $v27.e0
    vadd $v24, $v21, $v20
    sum8
    vmudn $v24, $v24, $v27.e1
    spv $v22, 0, 0, s1
    spv $v23, 0, 8, s1
    addiu s1, s1, 16
    ssv $v24, 0, 0, s5
    addiu s5, s5, 2
.Lnext:
    addiu s6, s6, -1
    bnez s6, .Lblock
    nop
    /* Delay the trailer until every input it could overwrite is dead. */
    lqv $v16, 0, 16, t9
    lqv $v17, 0, 32, t9
    addiu s3, s3, -1
    addiu s2, s2, 8
    sqv $v16, 0, 0, s1
    bnez s4, .Ldone
    addiu s1, s1, 16
    sqv $v17, 0, 0, s1
    addiu s1, s1, 16
.Ldone:
    bnez s3, .Lslab
    nop
    break
    nop

.Lvalue:
    /* Q8 has true FP32 division, not the affine inverse convention.
     * Compute floor(|x| * rounded_reciprocal * 65536) in two pieces.
     * Record a group for CPU repair if within 32 units of a midpoint.
     * x=0 must not receive an implicit mantissa at maximum reciprocal. */
    lsv $v06, 0, 0, t0
    lsv $v06, 2, 0, t1
    lsv $v06, 4, 0, t2
    lsv $v06, 6, 0, t3
    lsv $v06, 8, 0, t4
    lsv $v06, 10, 0, t5
    lsv $v06, 12, 0, t6
    lsv $v06, 14, 0, t7
    vne $v12, $v02, $v30
    vmrg $v06, $v06, $v30
    vmudl $v07, $v11, $v06
    vmadn $v07, $v10, $v06
    vsar $v17, COP2_ACC_LO
    vsar $v18, COP2_ACC_MD
    vxor $v14, $v17, $v31.e5
    vaddc $v19, $v17, $v31.e5
    vadd $v18, $v18, $v30
    vabs $v20, $v05, $v18
    vabs $v15, $v14, $v14
    vlt $v16, $v15, $v27.e6
    addiu s0, s0, 32
    addiu s6, s6, -1
    sqv $v20, 0, 0, s1
    cfc2 t0, $1
    addiu t8, t8, 1
    sb t0, -1(t8)
    bnez s6, .Lblock
    addiu s1, s1, 16
    addiu s3, s3, -1
    bnez s3, .Lslab
    addiu s2, s2, 8
    break
    nop
.balign 8
