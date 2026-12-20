#include <rsp.inc>
.set noreorder
.set noat
.text
.globl _start
/* [000,400) x' = x + 8192 as uint16 [400,800) [800,c00) weight chunks, two rows each
 * [c00,c60) [c60,cc0) result limbs LO,MD,HI per row, [f00) command: x', weights, out, chunks */
.macro waitdma
1:
    mfc0  t0, $4
    andi  t0, t0, 0x0c
    bnez  t0, 1b
    nop
.endm
_start:
    lw    s0, 0xf00(zero)
    lw    s1, 0xf04(zero)
    lw    s2, 0xf08(zero)
    lw    s3, 0xf0c(zero)
    mtc0  zero, $0
    mtc0  s0, $1
    ori   t0, zero, 1023
    mtc0  t0, $2
    waitdma
    ori   s5, zero, 0x400
    mtc0  s5, $0
    mtc0  s1, $1
    ori   t0, zero, 1023
    mtc0  t0, $2
    addiu s1, s1, 1024
    ori   s6, zero, 0xc00
.Lchunk:
    waitdma
    addiu s3, s3, -1
    beqz  s3, .Lnonext
    xori  t1, s5, 0xc00
    mtc0  t1, $0
    mtc0  s1, $1
    ori   t0, zero, 1023
    mtc0  t0, $2
    addiu s1, s1, 1024
.Lnonext:
    move  t2, s5
    move  t3, s6
    ori   t4, zero, 2
.Lrow:
    lqv   $v00, 0, 0, zero
    lpv   $v04, 0, 0, t2
    lqv   $v01, 0, 16, zero
    lpv   $v05, 0, 8, t2
    lqv   $v02, 0, 32, zero
    lpv   $v06, 0, 16, t2
    vmudm $v25, $v04, $v00
    lqv   $v03, 0, 48, zero
    lpv   $v07, 0, 24, t2
    vmadm $v25, $v05, $v01
    lqv   $v00, 0, 64, zero
    lpv   $v04, 0, 32, t2
    vmadm $v25, $v06, $v02
    lqv   $v01, 0, 80, zero
    lpv   $v05, 0, 40, t2
    vmadm $v25, $v07, $v03
    lqv   $v02, 0, 96, zero
    lpv   $v06, 0, 48, t2
    vmadm $v25, $v04, $v00
    lqv   $v03, 0, 112, zero
    lpv   $v07, 0, 56, t2
    vmadm $v25, $v05, $v01
    lqv   $v00, 0, 128, zero
    lpv   $v04, 0, 64, t2
    vmadm $v25, $v06, $v02
    lqv   $v01, 0, 144, zero
    lpv   $v05, 0, 72, t2
    vmadm $v25, $v07, $v03
    lqv   $v02, 0, 160, zero
    lpv   $v06, 0, 80, t2
    vmadm $v25, $v04, $v00
    lqv   $v03, 0, 176, zero
    lpv   $v07, 0, 88, t2
    vmadm $v25, $v05, $v01
    lqv   $v00, 0, 192, zero
    lpv   $v04, 0, 96, t2
    vmadm $v25, $v06, $v02
    lqv   $v01, 0, 208, zero
    lpv   $v05, 0, 104, t2
    vmadm $v25, $v07, $v03
    lqv   $v02, 0, 224, zero
    lpv   $v06, 0, 112, t2
    vmadm $v25, $v04, $v00
    lqv   $v03, 0, 240, zero
    lpv   $v07, 0, 120, t2
    vmadm $v25, $v05, $v01
    lqv   $v00, 0, 256, zero
    lpv   $v04, 0, 128, t2
    vmadm $v25, $v06, $v02
    lqv   $v01, 0, 272, zero
    lpv   $v05, 0, 136, t2
    vmadm $v25, $v07, $v03
    lqv   $v02, 0, 288, zero
    lpv   $v06, 0, 144, t2
    vmadm $v25, $v04, $v00
    lqv   $v03, 0, 304, zero
    lpv   $v07, 0, 152, t2
    vmadm $v25, $v05, $v01
    lqv   $v00, 0, 320, zero
    lpv   $v04, 0, 160, t2
    vmadm $v25, $v06, $v02
    lqv   $v01, 0, 336, zero
    lpv   $v05, 0, 168, t2
    vmadm $v25, $v07, $v03
    lqv   $v02, 0, 352, zero
    lpv   $v06, 0, 176, t2
    vmadm $v25, $v04, $v00
    lqv   $v03, 0, 368, zero
    lpv   $v07, 0, 184, t2
    vmadm $v25, $v05, $v01
    lqv   $v00, 0, 384, zero
    lpv   $v04, 0, 192, t2
    vmadm $v25, $v06, $v02
    lqv   $v01, 0, 400, zero
    lpv   $v05, 0, 200, t2
    vmadm $v25, $v07, $v03
    lqv   $v02, 0, 416, zero
    lpv   $v06, 0, 208, t2
    vmadm $v25, $v04, $v00
    lqv   $v03, 0, 432, zero
    lpv   $v07, 0, 216, t2
    vmadm $v25, $v05, $v01
    lqv   $v00, 0, 448, zero
    lpv   $v04, 0, 224, t2
    vmadm $v25, $v06, $v02
    lqv   $v01, 0, 464, zero
    lpv   $v05, 0, 232, t2
    vmadm $v25, $v07, $v03
    lqv   $v02, 0, 480, zero
    lpv   $v06, 0, 240, t2
    vmadm $v25, $v04, $v00
    lqv   $v03, 0, 496, zero
    lpv   $v07, 0, 248, t2
    vmadm $v25, $v05, $v01
    lqv   $v00, 0, 512, zero
    lpv   $v04, 0, 256, t2
    vmadm $v25, $v06, $v02
    lqv   $v01, 0, 528, zero
    lpv   $v05, 0, 264, t2
    vmadm $v25, $v07, $v03
    lqv   $v02, 0, 544, zero
    lpv   $v06, 0, 272, t2
    vmadm $v25, $v04, $v00
    lqv   $v03, 0, 560, zero
    lpv   $v07, 0, 280, t2
    vmadm $v25, $v05, $v01
    lqv   $v00, 0, 576, zero
    lpv   $v04, 0, 288, t2
    vmadm $v25, $v06, $v02
    lqv   $v01, 0, 592, zero
    lpv   $v05, 0, 296, t2
    vmadm $v25, $v07, $v03
    lqv   $v02, 0, 608, zero
    lpv   $v06, 0, 304, t2
    vmadm $v25, $v04, $v00
    lqv   $v03, 0, 624, zero
    lpv   $v07, 0, 312, t2
    vmadm $v25, $v05, $v01
    lqv   $v00, 0, 640, zero
    lpv   $v04, 0, 320, t2
    vmadm $v25, $v06, $v02
    lqv   $v01, 0, 656, zero
    lpv   $v05, 0, 328, t2
    vmadm $v25, $v07, $v03
    lqv   $v02, 0, 672, zero
    lpv   $v06, 0, 336, t2
    vmadm $v25, $v04, $v00
    lqv   $v03, 0, 688, zero
    lpv   $v07, 0, 344, t2
    vmadm $v25, $v05, $v01
    lqv   $v00, 0, 704, zero
    lpv   $v04, 0, 352, t2
    vmadm $v25, $v06, $v02
    lqv   $v01, 0, 720, zero
    lpv   $v05, 0, 360, t2
    vmadm $v25, $v07, $v03
    lqv   $v02, 0, 736, zero
    lpv   $v06, 0, 368, t2
    vmadm $v25, $v04, $v00
    lqv   $v03, 0, 752, zero
    lpv   $v07, 0, 376, t2
    vmadm $v25, $v05, $v01
    lqv   $v00, 0, 768, zero
    lpv   $v04, 0, 384, t2
    vmadm $v25, $v06, $v02
    lqv   $v01, 0, 784, zero
    lpv   $v05, 0, 392, t2
    vmadm $v25, $v07, $v03
    lqv   $v02, 0, 800, zero
    lpv   $v06, 0, 400, t2
    vmadm $v25, $v04, $v00
    lqv   $v03, 0, 816, zero
    lpv   $v07, 0, 408, t2
    vmadm $v25, $v05, $v01
    lqv   $v00, 0, 832, zero
    lpv   $v04, 0, 416, t2
    vmadm $v25, $v06, $v02
    lqv   $v01, 0, 848, zero
    lpv   $v05, 0, 424, t2
    vmadm $v25, $v07, $v03
    lqv   $v02, 0, 864, zero
    lpv   $v06, 0, 432, t2
    vmadm $v25, $v04, $v00
    lqv   $v03, 0, 880, zero
    lpv   $v07, 0, 440, t2
    vmadm $v25, $v05, $v01
    lqv   $v00, 0, 896, zero
    lpv   $v04, 0, 448, t2
    vmadm $v25, $v06, $v02
    lqv   $v01, 0, 912, zero
    lpv   $v05, 0, 456, t2
    vmadm $v25, $v07, $v03
    lqv   $v02, 0, 928, zero
    lpv   $v06, 0, 464, t2
    vmadm $v25, $v04, $v00
    lqv   $v03, 0, 944, zero
    lpv   $v07, 0, 472, t2
    vmadm $v25, $v05, $v01
    lqv   $v00, 0, 960, zero
    lpv   $v04, 0, 480, t2
    vmadm $v25, $v06, $v02
    lqv   $v01, 0, 976, zero
    lpv   $v05, 0, 488, t2
    vmadm $v25, $v07, $v03
    lqv   $v02, 0, 992, zero
    lpv   $v06, 0, 496, t2
    vmadm $v25, $v04, $v00
    lqv   $v03, 0, 1008, zero
    lpv   $v07, 0, 504, t2
    vmadm $v25, $v05, $v01
    vmadm $v25, $v06, $v02
    vmadm $v25, $v07, $v03
    vsar  $v24, COP2_ACC_LO
    vsar  $v26, COP2_ACC_MD
    vsar  $v27, COP2_ACC_HI
    sqv   $v24, 0, 0, t3
    sqv   $v26, 0, 16, t3
    sqv   $v27, 0, 32, t3
    addiu t2, t2, 512
    addiu t4, t4, -1
    bnez  t4, .Lrow
    addiu t3, t3, 48
    waitdma
    mtc0  s6, $0
    mtc0  s2, $1
    ori   t0, zero, 95
    mtc0  t0, $3
    addiu s2, s2, 96
    xori  s6, s6, 0x60
    move  s5, t1
    bnez  s3, .Lchunk
    nop
    waitdma
    break
    nop
.data
.balign 8
.word 0, 0
