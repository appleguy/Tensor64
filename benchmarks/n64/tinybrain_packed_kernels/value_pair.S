/* Same PC, DMEM, return slicing and math as packed V6A.
 * DMEM [000,800) column-major s8, [800,a00) A12, [a00,b00) HI:MD.
 * One group of 32 columns produces eight rows. LPV expands to signed
 * weight << 8. Worst |dot| <= 8384512, so dot * 2^24 fits signed ACC.
 * A rolling bank of eight vectors keeps four issue groups between LPV
 * and its VMADH and no source/destination reuse in the same pair. */
#include <rsp.inc>
.set noreorder
.set noat
.text
.globl _start
_start:
    addiu t0, zero, 0x800
    addiu t1, zero, 0
    addiu t2, zero, 0xa00
    addiu t3, zero, 8
.Lgroup:
    lqv $v00, 0, 0, t0
    lqv $v01, 0, 16, t0
    lqv $v02, 0, 32, t0
    lqv $v03, 0, 48, t0
    lpv $v04, 0, 0, t1
    lpv $v05, 0, 8, t1
    lpv $v06, 0, 16, t1
    lpv $v07, 0, 24, t1

    /* Each scalar-unit LPV can issue with the following vector op. */
    lpv $v08, 0, 32, t1
    vmudh $v12, $v04, $v00.e0
    lpv $v09, 0, 40, t1
    vmadh $v12, $v05, $v00.e1
    lpv $v10, 0, 48, t1
    vmadh $v12, $v06, $v00.e2
    lpv $v11, 0, 56, t1
    vmadh $v12, $v07, $v00.e3
    lpv $v04, 0, 64, t1
    vmadh $v12, $v08, $v00.e4
    lpv $v05, 0, 72, t1
    vmadh $v12, $v09, $v00.e5
    lpv $v06, 0, 80, t1
    vmadh $v12, $v10, $v00.e6
    lpv $v07, 0, 88, t1
    vmadh $v12, $v11, $v00.e7
    lpv $v08, 0, 96, t1
    vmadh $v12, $v04, $v01.e0
    lpv $v09, 0, 104, t1
    vmadh $v12, $v05, $v01.e1
    lpv $v10, 0, 112, t1
    vmadh $v12, $v06, $v01.e2
    lpv $v11, 0, 120, t1
    vmadh $v12, $v07, $v01.e3
    lpv $v04, 0, 128, t1
    vmadh $v12, $v08, $v01.e4
    lpv $v05, 0, 136, t1
    vmadh $v12, $v09, $v01.e5
    lpv $v06, 0, 144, t1
    vmadh $v12, $v10, $v01.e6
    lpv $v07, 0, 152, t1
    vmadh $v12, $v11, $v01.e7
    lpv $v08, 0, 160, t1
    vmadh $v12, $v04, $v02.e0
    lpv $v09, 0, 168, t1
    vmadh $v12, $v05, $v02.e1
    lpv $v10, 0, 176, t1
    vmadh $v12, $v06, $v02.e2
    lpv $v11, 0, 184, t1
    vmadh $v12, $v07, $v02.e3
    lpv $v04, 0, 192, t1
    vmadh $v12, $v08, $v02.e4
    lpv $v05, 0, 200, t1
    vmadh $v12, $v09, $v02.e5
    lpv $v06, 0, 208, t1
    vmadh $v12, $v10, $v02.e6
    lpv $v07, 0, 216, t1
    vmadh $v12, $v11, $v02.e7
    lpv $v08, 0, 224, t1
    vmadh $v12, $v04, $v03.e0
    lpv $v09, 0, 232, t1
    vmadh $v12, $v05, $v03.e1
    lpv $v10, 0, 240, t1
    vmadh $v12, $v06, $v03.e2
    lpv $v11, 0, 248, t1
    vmadh $v12, $v07, $v03.e3

    addiu t0, t0, 64
    vmadh $v12, $v08, $v03.e4
    vmadh $v12, $v09, $v03.e5
    vmadh $v12, $v10, $v03.e6
    vmadh $v12, $v11, $v03.e7
    vsar $v13, COP2_ACC_HI
    vsar $v14, COP2_ACC_MD
    addiu t1, t1, 256
    addiu t3, t3, -1
    addiu t2, t2, 32
    sqv $v13, 0, -32, t2
    bnez t3, .Lgroup
    sqv $v14, 0, -16, t2
    break
    nop
    /* Match the 352-byte V6A upload, including its harmless tail. */
    .balign 32, 0
