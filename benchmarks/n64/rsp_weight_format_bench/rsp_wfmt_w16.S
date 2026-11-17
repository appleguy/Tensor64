#include <rsp.inc>
.set noreorder
.set at
.text
.globl _start
_start:
    lw s1, 0(zero)
    lqv $v24, 0, 16, zero
    lqv $v25, 0, 32, zero
    lqv $v26, 0, 48, zero
    lqv $v27, 0, 64, zero
    addiu t9, zero, 256
.Lrep:
    # LOOP_BEGIN
    addiu t8, zero, 768
    lqv $v28, 0, 0, t9
    lqv $v00, 0, 0, t8
    lqv $v01, 0, 16, t8
    lqv $v02, 0, 32, t8
    lqv $v03, 0, 48, t8
    lqv $v29, 0, 16, t9
    vmudh $v30, $v00, $v28.e0
    lqv $v04, 0, 64, t8
    vmadh $v30, $v01, $v28.e1
    lqv $v05, 0, 80, t8
    vmadh $v30, $v02, $v28.e2
    lqv $v06, 0, 96, t8
    vmadh $v30, $v03, $v28.e3
    lqv $v07, 0, 112, t8
    vmadh $v30, $v04, $v28.e4
    lqv $v00, 0, 128, t8
    vmadh $v30, $v05, $v28.e5
    lqv $v01, 0, 144, t8
    vmadh $v30, $v06, $v28.e6
    lqv $v02, 0, 160, t8
    vmadh $v30, $v07, $v28.e7
    lqv $v03, 0, 176, t8
    lqv $v28, 0, 32, t9
    vmadh $v30, $v00, $v29.e0
    lqv $v04, 0, 192, t8
    vmadh $v30, $v01, $v29.e1
    lqv $v05, 0, 208, t8
    vmadh $v30, $v02, $v29.e2
    lqv $v06, 0, 224, t8
    vmadh $v30, $v03, $v29.e3
    lqv $v07, 0, 240, t8
    vmadh $v30, $v04, $v29.e4
    lqv $v00, 0, 256, t8
    vmadh $v30, $v05, $v29.e5
    lqv $v01, 0, 272, t8
    vmadh $v30, $v06, $v29.e6
    lqv $v02, 0, 288, t8
    vmadh $v30, $v07, $v29.e7
    lqv $v03, 0, 304, t8
    lqv $v29, 0, 48, t9
    vmadh $v30, $v00, $v28.e0
    lqv $v04, 0, 320, t8
    vmadh $v30, $v01, $v28.e1
    lqv $v05, 0, 336, t8
    vmadh $v30, $v02, $v28.e2
    lqv $v06, 0, 352, t8
    vmadh $v30, $v03, $v28.e3
    lqv $v07, 0, 368, t8
    vmadh $v30, $v04, $v28.e4
    lqv $v00, 0, 384, t8
    vmadh $v30, $v05, $v28.e5
    lqv $v01, 0, 400, t8
    vmadh $v30, $v06, $v28.e6
    lqv $v02, 0, 416, t8
    vmadh $v30, $v07, $v28.e7
    lqv $v03, 0, 432, t8
    lqv $v28, 0, 64, t9
    vmadh $v30, $v00, $v29.e0
    lqv $v04, 0, 448, t8
    vmadh $v30, $v01, $v29.e1
    lqv $v05, 0, 464, t8
    vmadh $v30, $v02, $v29.e2
    lqv $v06, 0, 480, t8
    vmadh $v30, $v03, $v29.e3
    lqv $v07, 0, 496, t8
    vmadh $v30, $v04, $v29.e4
    lqv $v00, 0, 512, t8
    vmadh $v30, $v05, $v29.e5
    lqv $v01, 0, 528, t8
    vmadh $v30, $v06, $v29.e6
    lqv $v02, 0, 544, t8
    vmadh $v30, $v07, $v29.e7
    lqv $v03, 0, 560, t8
    lqv $v29, 0, 80, t9
    vmadh $v30, $v00, $v28.e0
    lqv $v04, 0, 576, t8
    vmadh $v30, $v01, $v28.e1
    lqv $v05, 0, 592, t8
    vmadh $v30, $v02, $v28.e2
    lqv $v06, 0, 608, t8
    vmadh $v30, $v03, $v28.e3
    lqv $v07, 0, 624, t8
    vmadh $v30, $v04, $v28.e4
    lqv $v00, 0, 640, t8
    vmadh $v30, $v05, $v28.e5
    lqv $v01, 0, 656, t8
    vmadh $v30, $v06, $v28.e6
    lqv $v02, 0, 672, t8
    vmadh $v30, $v07, $v28.e7
    lqv $v03, 0, 688, t8
    lqv $v28, 0, 96, t9
    vmadh $v30, $v00, $v29.e0
    lqv $v04, 0, 704, t8
    vmadh $v30, $v01, $v29.e1
    lqv $v05, 0, 720, t8
    vmadh $v30, $v02, $v29.e2
    lqv $v06, 0, 736, t8
    vmadh $v30, $v03, $v29.e3
    lqv $v07, 0, 752, t8
    vmadh $v30, $v04, $v29.e4
    lqv $v00, 0, 768, t8
    vmadh $v30, $v05, $v29.e5
    lqv $v01, 0, 784, t8
    vmadh $v30, $v06, $v29.e6
    lqv $v02, 0, 800, t8
    vmadh $v30, $v07, $v29.e7
    lqv $v03, 0, 816, t8
    lqv $v29, 0, 112, t9
    vmadh $v30, $v00, $v28.e0
    lqv $v04, 0, 832, t8
    vmadh $v30, $v01, $v28.e1
    lqv $v05, 0, 848, t8
    vmadh $v30, $v02, $v28.e2
    lqv $v06, 0, 864, t8
    vmadh $v30, $v03, $v28.e3
    lqv $v07, 0, 880, t8
    vmadh $v30, $v04, $v28.e4
    lqv $v00, 0, 896, t8
    vmadh $v30, $v05, $v28.e5
    lqv $v01, 0, 912, t8
    vmadh $v30, $v06, $v28.e6
    lqv $v02, 0, 928, t8
    vmadh $v30, $v07, $v28.e7
    lqv $v03, 0, 944, t8
    lqv $v28, 0, 128, t9
    vmadh $v30, $v00, $v29.e0
    lqv $v04, 0, 960, t8
    vmadh $v30, $v01, $v29.e1
    lqv $v05, 0, 976, t8
    vmadh $v30, $v02, $v29.e2
    lqv $v06, 0, 992, t8
    vmadh $v30, $v03, $v29.e3
    lqv $v07, 0, 1008, t8
    vmadh $v30, $v04, $v29.e4
    addiu t8, t8, 1024
    lqv $v00, 0, 0, t8
    vmadh $v30, $v05, $v29.e5
    lqv $v01, 0, 16, t8
    vmadh $v30, $v06, $v29.e6
    lqv $v02, 0, 32, t8
    vmadh $v30, $v07, $v29.e7
    lqv $v03, 0, 48, t8
    lqv $v29, 0, 144, t9
    vmadh $v30, $v00, $v28.e0
    lqv $v04, 0, 64, t8
    vmadh $v30, $v01, $v28.e1
    lqv $v05, 0, 80, t8
    vmadh $v30, $v02, $v28.e2
    lqv $v06, 0, 96, t8
    vmadh $v30, $v03, $v28.e3
    lqv $v07, 0, 112, t8
    vmadh $v30, $v04, $v28.e4
    lqv $v00, 0, 128, t8
    vmadh $v30, $v05, $v28.e5
    lqv $v01, 0, 144, t8
    vmadh $v30, $v06, $v28.e6
    lqv $v02, 0, 160, t8
    vmadh $v30, $v07, $v28.e7
    lqv $v03, 0, 176, t8
    lqv $v28, 0, 160, t9
    vmadh $v30, $v00, $v29.e0
    lqv $v04, 0, 192, t8
    vmadh $v30, $v01, $v29.e1
    lqv $v05, 0, 208, t8
    vmadh $v30, $v02, $v29.e2
    lqv $v06, 0, 224, t8
    vmadh $v30, $v03, $v29.e3
    lqv $v07, 0, 240, t8
    vmadh $v30, $v04, $v29.e4
    lqv $v00, 0, 256, t8
    vmadh $v30, $v05, $v29.e5
    lqv $v01, 0, 272, t8
    vmadh $v30, $v06, $v29.e6
    lqv $v02, 0, 288, t8
    vmadh $v30, $v07, $v29.e7
    lqv $v03, 0, 304, t8
    lqv $v29, 0, 176, t9
    vmadh $v30, $v00, $v28.e0
    lqv $v04, 0, 320, t8
    vmadh $v30, $v01, $v28.e1
    lqv $v05, 0, 336, t8
    vmadh $v30, $v02, $v28.e2
    lqv $v06, 0, 352, t8
    vmadh $v30, $v03, $v28.e3
    lqv $v07, 0, 368, t8
    vmadh $v30, $v04, $v28.e4
    lqv $v00, 0, 384, t8
    vmadh $v30, $v05, $v28.e5
    lqv $v01, 0, 400, t8
    vmadh $v30, $v06, $v28.e6
    lqv $v02, 0, 416, t8
    vmadh $v30, $v07, $v28.e7
    lqv $v03, 0, 432, t8
    lqv $v28, 0, 192, t9
    vmadh $v30, $v00, $v29.e0
    lqv $v04, 0, 448, t8
    vmadh $v30, $v01, $v29.e1
    lqv $v05, 0, 464, t8
    vmadh $v30, $v02, $v29.e2
    lqv $v06, 0, 480, t8
    vmadh $v30, $v03, $v29.e3
    lqv $v07, 0, 496, t8
    vmadh $v30, $v04, $v29.e4
    lqv $v00, 0, 512, t8
    vmadh $v30, $v05, $v29.e5
    lqv $v01, 0, 528, t8
    vmadh $v30, $v06, $v29.e6
    lqv $v02, 0, 544, t8
    vmadh $v30, $v07, $v29.e7
    lqv $v03, 0, 560, t8
    lqv $v29, 0, 208, t9
    vmadh $v30, $v00, $v28.e0
    lqv $v04, 0, 576, t8
    vmadh $v30, $v01, $v28.e1
    lqv $v05, 0, 592, t8
    vmadh $v30, $v02, $v28.e2
    lqv $v06, 0, 608, t8
    vmadh $v30, $v03, $v28.e3
    lqv $v07, 0, 624, t8
    vmadh $v30, $v04, $v28.e4
    lqv $v00, 0, 640, t8
    vmadh $v30, $v05, $v28.e5
    lqv $v01, 0, 656, t8
    vmadh $v30, $v06, $v28.e6
    lqv $v02, 0, 672, t8
    vmadh $v30, $v07, $v28.e7
    lqv $v03, 0, 688, t8
    lqv $v28, 0, 224, t9
    vmadh $v30, $v00, $v29.e0
    lqv $v04, 0, 704, t8
    vmadh $v30, $v01, $v29.e1
    lqv $v05, 0, 720, t8
    vmadh $v30, $v02, $v29.e2
    lqv $v06, 0, 736, t8
    vmadh $v30, $v03, $v29.e3
    lqv $v07, 0, 752, t8
    vmadh $v30, $v04, $v29.e4
    lqv $v00, 0, 768, t8
    vmadh $v30, $v05, $v29.e5
    lqv $v01, 0, 784, t8
    vmadh $v30, $v06, $v29.e6
    lqv $v02, 0, 800, t8
    vmadh $v30, $v07, $v29.e7
    lqv $v03, 0, 816, t8
    lqv $v29, 0, 240, t9
    vmadh $v30, $v00, $v28.e0
    lqv $v04, 0, 832, t8
    vmadh $v30, $v01, $v28.e1
    lqv $v05, 0, 848, t8
    vmadh $v30, $v02, $v28.e2
    lqv $v06, 0, 864, t8
    vmadh $v30, $v03, $v28.e3
    lqv $v07, 0, 880, t8
    vmadh $v30, $v04, $v28.e4
    lqv $v00, 0, 896, t8
    vmadh $v30, $v05, $v28.e5
    lqv $v01, 0, 912, t8
    vmadh $v30, $v06, $v28.e6
    lqv $v02, 0, 928, t8
    vmadh $v30, $v07, $v28.e7
    lqv $v03, 0, 944, t8
    vmadh $v30, $v00, $v29.e0
    lqv $v04, 0, 960, t8
    vmadh $v30, $v01, $v29.e1
    lqv $v05, 0, 976, t8
    vmadh $v30, $v02, $v29.e2
    lqv $v06, 0, 992, t8
    vmadh $v30, $v03, $v29.e3
    lqv $v07, 0, 1008, t8
    vmadh $v30, $v04, $v29.e4
    vmadh $v30, $v05, $v29.e5
    vmadh $v30, $v06, $v29.e6
    vmadh $v30, $v07, $v29.e7
    addiu s1, s1, -1
    bgtz s1, .Lrep
    nop
    # LOOP_END
    vsar $v30, COP2_ACC_MD
    vsar $v31, COP2_ACC_HI
    sqv $v31, 0, 512, zero
    sqv $v30, 0, 528, zero
    mtc0 zero, COP0_SEMAPHORE
    break
    nop

.data
.align 3
.word 0, 0
