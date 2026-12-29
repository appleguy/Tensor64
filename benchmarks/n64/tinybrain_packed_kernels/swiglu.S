/* One halted task for all 512 channels. DMEM 000..40f = 513 Q15 knots
 * and alignment, 480..c7f = {gate[8],up[8]} -> {hi[8],lo[8]} in place,
 * c80..cbf = 16 {fraction,integer} block multipliers, d00..d0f = indices.
 * No DMA inside the task. The CPU joins both directions. */
#include <rsp.inc>
.set noreorder
.set noat
.text
.globl _start

.macro knot reg, byte
    srl    \reg, \reg, 5
    andi   \reg, \reg, 0x3fe
    lsv    $v08, \byte, 0, \reg
    lsv    $v09, \byte, 2, \reg
.endm

_start:
    ori     t0, zero, 512
    ori     t1, zero, 64
    ori     t2, zero, 63
    mtc2    t0, $v31.e0
    mtc2    t1, $v31.e1
    mtc2    t2, $v31.e2
    vxor    $v30, $v30, $v30
    vor     $v29, $v30, $v31.e0
    ori     s0, zero, 0x480
    ori     s1, zero, 0xc80
    ori     s2, zero, 0xcc0
.Lblock:
    llv     $v02, 0, 0, s1
    addiu   s1, s1, 4
    addiu   s3, s0, 128
.Lgroup:
    lqv     $v00, 0, 0, s0
    lqv     $v01, 0, 16, s0
    vabs    $v03, $v00, $v00
    vge     $v04, $v00, $v30
    /* Q11 address = clamp(round(|gate_code| * (int + frac/65536))). */
    vmudn   $v05, $v29, $v31.e1
    vmadm   $v05, $v03, $v02.e0
    vmadh   $v05, $v03, $v02.e1
    ori     t8, zero, 0xd00
    vand    $v06, $v05, $v31.e2
    sqv     $v05, 0, 0, t8
    vmudn   $v06, $v06, $v31.e0
    lhu     t0, 0(t8)
    lhu     t1, 2(t8)
    lhu     t2, 4(t8)
    lhu     t3, 6(t8)
    lhu     t4, 8(t8)
    lhu     t5, 10(t8)
    lhu     t6, 12(t8)
    lhu     t7, 14(t8)
    knot    t0, 0
    knot    t1, 2
    knot    t2, 4
    knot    t3, 6
    knot    t4, 8
    knot    t5, 10
    knot    t6, 12
    knot    t7, 14
    /* SiLU(g) = max(g,0) - |g| * sigmoid(-|g|). */
    vsub    $v10, $v09, $v08
    vmulf   $v11, $v10, $v06
    vadd    $v12, $v08, $v11
    vmulf   $v13, $v03, $v12
    vsub    $v14, $v04, $v13
    vmudh   $v15, $v14, $v01
    vsar    $v16, COP2_ACC_HI
    vsar    $v17, COP2_ACC_MD
    sqv     $v16, 0, 0, s0
    sqv     $v17, 0, 16, s0
    addiu   s0, s0, 32
    bne     s0, s3, .Lgroup
    nop
    bne     s1, s2, .Lblock
    nop
    break
    nop
.balign 8
