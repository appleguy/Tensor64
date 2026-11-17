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
    luv $v00, 0, 0, t8
    luv $v01, 0, 8, t8
    luv $v02, 0, 16, t8
    luv $v03, 0, 24, t8
    lqv $v29, 0, 16, t9
    vmudh $v30, $v00, $v28.e0
    luv $v04, 0, 32, t8
    vmadh $v30, $v01, $v28.e1
    luv $v05, 0, 40, t8
    vmadh $v30, $v02, $v28.e2
    luv $v06, 0, 48, t8
    vmadh $v30, $v03, $v28.e3
    luv $v07, 0, 56, t8
    vmadh $v30, $v04, $v28.e4
    luv $v00, 0, 64, t8
    vmadh $v30, $v05, $v28.e5
    luv $v01, 0, 72, t8
    vmadh $v30, $v06, $v28.e6
    luv $v02, 0, 80, t8
    vmadh $v30, $v07, $v28.e7
    luv $v03, 0, 88, t8
    lqv $v28, 0, 32, t9
    vmadh $v30, $v00, $v29.e0
    luv $v04, 0, 96, t8
    vmadh $v30, $v01, $v29.e1
    luv $v05, 0, 104, t8
    vmadh $v30, $v02, $v29.e2
    luv $v06, 0, 112, t8
    vmadh $v30, $v03, $v29.e3
    luv $v07, 0, 120, t8
    vmadh $v30, $v04, $v29.e4
    luv $v00, 0, 128, t8
    vmadh $v30, $v05, $v29.e5
    luv $v01, 0, 136, t8
    vmadh $v30, $v06, $v29.e6
    luv $v02, 0, 144, t8
    vmadh $v30, $v07, $v29.e7
    luv $v03, 0, 152, t8
    lqv $v29, 0, 48, t9
    vmadh $v30, $v00, $v28.e0
    luv $v04, 0, 160, t8
    vmadh $v30, $v01, $v28.e1
    luv $v05, 0, 168, t8
    vmadh $v30, $v02, $v28.e2
    luv $v06, 0, 176, t8
    vmadh $v30, $v03, $v28.e3
    luv $v07, 0, 184, t8
    vmadh $v30, $v04, $v28.e4
    luv $v00, 0, 192, t8
    vmadh $v30, $v05, $v28.e5
    luv $v01, 0, 200, t8
    vmadh $v30, $v06, $v28.e6
    luv $v02, 0, 208, t8
    vmadh $v30, $v07, $v28.e7
    luv $v03, 0, 216, t8
    lqv $v28, 0, 64, t9
    vmadh $v30, $v00, $v29.e0
    luv $v04, 0, 224, t8
    vmadh $v30, $v01, $v29.e1
    luv $v05, 0, 232, t8
    vmadh $v30, $v02, $v29.e2
    luv $v06, 0, 240, t8
    vmadh $v30, $v03, $v29.e3
    luv $v07, 0, 248, t8
    vmadh $v30, $v04, $v29.e4
    luv $v00, 0, 256, t8
    vmadh $v30, $v05, $v29.e5
    luv $v01, 0, 264, t8
    vmadh $v30, $v06, $v29.e6
    luv $v02, 0, 272, t8
    vmadh $v30, $v07, $v29.e7
    luv $v03, 0, 280, t8
    lqv $v29, 0, 80, t9
    vmadh $v30, $v00, $v28.e0
    luv $v04, 0, 288, t8
    vmadh $v30, $v01, $v28.e1
    luv $v05, 0, 296, t8
    vmadh $v30, $v02, $v28.e2
    luv $v06, 0, 304, t8
    vmadh $v30, $v03, $v28.e3
    luv $v07, 0, 312, t8
    vmadh $v30, $v04, $v28.e4
    luv $v00, 0, 320, t8
    vmadh $v30, $v05, $v28.e5
    luv $v01, 0, 328, t8
    vmadh $v30, $v06, $v28.e6
    luv $v02, 0, 336, t8
    vmadh $v30, $v07, $v28.e7
    luv $v03, 0, 344, t8
    lqv $v28, 0, 96, t9
    vmadh $v30, $v00, $v29.e0
    luv $v04, 0, 352, t8
    vmadh $v30, $v01, $v29.e1
    luv $v05, 0, 360, t8
    vmadh $v30, $v02, $v29.e2
    luv $v06, 0, 368, t8
    vmadh $v30, $v03, $v29.e3
    luv $v07, 0, 376, t8
    vmadh $v30, $v04, $v29.e4
    luv $v00, 0, 384, t8
    vmadh $v30, $v05, $v29.e5
    luv $v01, 0, 392, t8
    vmadh $v30, $v06, $v29.e6
    luv $v02, 0, 400, t8
    vmadh $v30, $v07, $v29.e7
    luv $v03, 0, 408, t8
    lqv $v29, 0, 112, t9
    vmadh $v30, $v00, $v28.e0
    luv $v04, 0, 416, t8
    vmadh $v30, $v01, $v28.e1
    luv $v05, 0, 424, t8
    vmadh $v30, $v02, $v28.e2
    luv $v06, 0, 432, t8
    vmadh $v30, $v03, $v28.e3
    luv $v07, 0, 440, t8
    vmadh $v30, $v04, $v28.e4
    luv $v00, 0, 448, t8
    vmadh $v30, $v05, $v28.e5
    luv $v01, 0, 456, t8
    vmadh $v30, $v06, $v28.e6
    luv $v02, 0, 464, t8
    vmadh $v30, $v07, $v28.e7
    luv $v03, 0, 472, t8
    lqv $v28, 0, 128, t9
    vmadh $v30, $v00, $v29.e0
    luv $v04, 0, 480, t8
    vmadh $v30, $v01, $v29.e1
    luv $v05, 0, 488, t8
    vmadh $v30, $v02, $v29.e2
    luv $v06, 0, 496, t8
    vmadh $v30, $v03, $v29.e3
    luv $v07, 0, 504, t8
    vmadh $v30, $v04, $v29.e4
    addiu t8, t8, 512
    luv $v00, 0, 0, t8
    vmadh $v30, $v05, $v29.e5
    luv $v01, 0, 8, t8
    vmadh $v30, $v06, $v29.e6
    luv $v02, 0, 16, t8
    vmadh $v30, $v07, $v29.e7
    luv $v03, 0, 24, t8
    lqv $v29, 0, 144, t9
    vmadh $v30, $v00, $v28.e0
    luv $v04, 0, 32, t8
    vmadh $v30, $v01, $v28.e1
    luv $v05, 0, 40, t8
    vmadh $v30, $v02, $v28.e2
    luv $v06, 0, 48, t8
    vmadh $v30, $v03, $v28.e3
    luv $v07, 0, 56, t8
    vmadh $v30, $v04, $v28.e4
    luv $v00, 0, 64, t8
    vmadh $v30, $v05, $v28.e5
    luv $v01, 0, 72, t8
    vmadh $v30, $v06, $v28.e6
    luv $v02, 0, 80, t8
    vmadh $v30, $v07, $v28.e7
    luv $v03, 0, 88, t8
    lqv $v28, 0, 160, t9
    vmadh $v30, $v00, $v29.e0
    luv $v04, 0, 96, t8
    vmadh $v30, $v01, $v29.e1
    luv $v05, 0, 104, t8
    vmadh $v30, $v02, $v29.e2
    luv $v06, 0, 112, t8
    vmadh $v30, $v03, $v29.e3
    luv $v07, 0, 120, t8
    vmadh $v30, $v04, $v29.e4
    luv $v00, 0, 128, t8
    vmadh $v30, $v05, $v29.e5
    luv $v01, 0, 136, t8
    vmadh $v30, $v06, $v29.e6
    luv $v02, 0, 144, t8
    vmadh $v30, $v07, $v29.e7
    luv $v03, 0, 152, t8
    lqv $v29, 0, 176, t9
    vmadh $v30, $v00, $v28.e0
    luv $v04, 0, 160, t8
    vmadh $v30, $v01, $v28.e1
    luv $v05, 0, 168, t8
    vmadh $v30, $v02, $v28.e2
    luv $v06, 0, 176, t8
    vmadh $v30, $v03, $v28.e3
    luv $v07, 0, 184, t8
    vmadh $v30, $v04, $v28.e4
    luv $v00, 0, 192, t8
    vmadh $v30, $v05, $v28.e5
    luv $v01, 0, 200, t8
    vmadh $v30, $v06, $v28.e6
    luv $v02, 0, 208, t8
    vmadh $v30, $v07, $v28.e7
    luv $v03, 0, 216, t8
    lqv $v28, 0, 192, t9
    vmadh $v30, $v00, $v29.e0
    luv $v04, 0, 224, t8
    vmadh $v30, $v01, $v29.e1
    luv $v05, 0, 232, t8
    vmadh $v30, $v02, $v29.e2
    luv $v06, 0, 240, t8
    vmadh $v30, $v03, $v29.e3
    luv $v07, 0, 248, t8
    vmadh $v30, $v04, $v29.e4
    luv $v00, 0, 256, t8
    vmadh $v30, $v05, $v29.e5
    luv $v01, 0, 264, t8
    vmadh $v30, $v06, $v29.e6
    luv $v02, 0, 272, t8
    vmadh $v30, $v07, $v29.e7
    luv $v03, 0, 280, t8
    lqv $v29, 0, 208, t9
    vmadh $v30, $v00, $v28.e0
    luv $v04, 0, 288, t8
    vmadh $v30, $v01, $v28.e1
    luv $v05, 0, 296, t8
    vmadh $v30, $v02, $v28.e2
    luv $v06, 0, 304, t8
    vmadh $v30, $v03, $v28.e3
    luv $v07, 0, 312, t8
    vmadh $v30, $v04, $v28.e4
    luv $v00, 0, 320, t8
    vmadh $v30, $v05, $v28.e5
    luv $v01, 0, 328, t8
    vmadh $v30, $v06, $v28.e6
    luv $v02, 0, 336, t8
    vmadh $v30, $v07, $v28.e7
    luv $v03, 0, 344, t8
    lqv $v28, 0, 224, t9
    vmadh $v30, $v00, $v29.e0
    luv $v04, 0, 352, t8
    vmadh $v30, $v01, $v29.e1
    luv $v05, 0, 360, t8
    vmadh $v30, $v02, $v29.e2
    luv $v06, 0, 368, t8
    vmadh $v30, $v03, $v29.e3
    luv $v07, 0, 376, t8
    vmadh $v30, $v04, $v29.e4
    luv $v00, 0, 384, t8
    vmadh $v30, $v05, $v29.e5
    luv $v01, 0, 392, t8
    vmadh $v30, $v06, $v29.e6
    luv $v02, 0, 400, t8
    vmadh $v30, $v07, $v29.e7
    luv $v03, 0, 408, t8
    lqv $v29, 0, 240, t9
    vmadh $v30, $v00, $v28.e0
    luv $v04, 0, 416, t8
    vmadh $v30, $v01, $v28.e1
    luv $v05, 0, 424, t8
    vmadh $v30, $v02, $v28.e2
    luv $v06, 0, 432, t8
    vmadh $v30, $v03, $v28.e3
    luv $v07, 0, 440, t8
    vmadh $v30, $v04, $v28.e4
    luv $v00, 0, 448, t8
    vmadh $v30, $v05, $v28.e5
    luv $v01, 0, 456, t8
    vmadh $v30, $v06, $v28.e6
    luv $v02, 0, 464, t8
    vmadh $v30, $v07, $v28.e7
    luv $v03, 0, 472, t8
    vmadh $v30, $v00, $v29.e0
    luv $v04, 0, 480, t8
    vmadh $v30, $v01, $v29.e1
    luv $v05, 0, 488, t8
    vmadh $v30, $v02, $v29.e2
    luv $v06, 0, 496, t8
    vmadh $v30, $v03, $v29.e3
    luv $v07, 0, 504, t8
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
