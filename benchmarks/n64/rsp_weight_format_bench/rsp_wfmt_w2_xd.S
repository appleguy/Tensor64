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
    lqv $v22, 0, 80, zero
    lqv $v23, 0, 96, zero
    addiu t7, zero, 3072
.Lrep:
    # LOOP_BEGIN
    addiu t8, zero, 768
    lqv $v28, 0, 0, t9
    luv $v16, 0, 0, t8
    luv $v17, 0, 8, t8
    luv $v18, 0, 16, t8
    vand $v00, $v16, $v23.e0
    vand $v01, $v16, $v23.e1
    vand $v02, $v16, $v23.e2
    luv $v19, 0, 24, t8
    lqv $v29, 0, 16, t9
    vmudh $v30, $v16, $v28.e0
    vand $v03, $v17, $v23.e0
    vmadh $v30, $v00, $v28.e1
    vand $v04, $v17, $v23.e1
    vmadh $v30, $v01, $v28.e2
    vand $v05, $v17, $v23.e2
    vmadh $v30, $v02, $v28.e3
    luv $v16, 0, 32, t8
    vmadh $v30, $v17, $v28.e4
    vand $v06, $v18, $v23.e0
    vmadh $v30, $v03, $v28.e5
    vand $v07, $v18, $v23.e1
    vmadh $v30, $v04, $v28.e6
    vand $v08, $v18, $v23.e2
    vmadh $v30, $v05, $v28.e7
    luv $v17, 0, 40, t8
    lqv $v28, 0, 32, t9
    vmadh $v30, $v18, $v29.e0
    vand $v09, $v19, $v23.e0
    vmadh $v30, $v06, $v29.e1
    vand $v10, $v19, $v23.e1
    vmadh $v30, $v07, $v29.e2
    vand $v11, $v19, $v23.e2
    vmadh $v30, $v08, $v29.e3
    luv $v18, 0, 48, t8
    vmadh $v30, $v19, $v29.e4
    vand $v00, $v16, $v23.e0
    vmadh $v30, $v09, $v29.e5
    vand $v01, $v16, $v23.e1
    vmadh $v30, $v10, $v29.e6
    vand $v02, $v16, $v23.e2
    vmadh $v30, $v11, $v29.e7
    luv $v19, 0, 56, t8
    lqv $v29, 0, 48, t9
    vmadh $v30, $v16, $v28.e0
    vand $v03, $v17, $v23.e0
    vmadh $v30, $v00, $v28.e1
    vand $v04, $v17, $v23.e1
    vmadh $v30, $v01, $v28.e2
    vand $v05, $v17, $v23.e2
    vmadh $v30, $v02, $v28.e3
    luv $v16, 0, 64, t8
    vmadh $v30, $v17, $v28.e4
    vand $v06, $v18, $v23.e0
    vmadh $v30, $v03, $v28.e5
    vand $v07, $v18, $v23.e1
    vmadh $v30, $v04, $v28.e6
    vand $v08, $v18, $v23.e2
    vmadh $v30, $v05, $v28.e7
    luv $v17, 0, 72, t8
    lqv $v28, 0, 64, t9
    vmadh $v30, $v18, $v29.e0
    vand $v09, $v19, $v23.e0
    vmadh $v30, $v06, $v29.e1
    vand $v10, $v19, $v23.e1
    vmadh $v30, $v07, $v29.e2
    vand $v11, $v19, $v23.e2
    vmadh $v30, $v08, $v29.e3
    luv $v18, 0, 80, t8
    vmadh $v30, $v19, $v29.e4
    vand $v00, $v16, $v23.e0
    vmadh $v30, $v09, $v29.e5
    vand $v01, $v16, $v23.e1
    vmadh $v30, $v10, $v29.e6
    vand $v02, $v16, $v23.e2
    vmadh $v30, $v11, $v29.e7
    luv $v19, 0, 88, t8
    lqv $v29, 0, 80, t9
    vmadh $v30, $v16, $v28.e0
    vand $v03, $v17, $v23.e0
    vmadh $v30, $v00, $v28.e1
    vand $v04, $v17, $v23.e1
    vmadh $v30, $v01, $v28.e2
    vand $v05, $v17, $v23.e2
    vmadh $v30, $v02, $v28.e3
    luv $v16, 0, 96, t8
    vmadh $v30, $v17, $v28.e4
    vand $v06, $v18, $v23.e0
    vmadh $v30, $v03, $v28.e5
    vand $v07, $v18, $v23.e1
    vmadh $v30, $v04, $v28.e6
    vand $v08, $v18, $v23.e2
    vmadh $v30, $v05, $v28.e7
    luv $v17, 0, 104, t8
    lqv $v28, 0, 96, t9
    vmadh $v30, $v18, $v29.e0
    vand $v09, $v19, $v23.e0
    vmadh $v30, $v06, $v29.e1
    vand $v10, $v19, $v23.e1
    vmadh $v30, $v07, $v29.e2
    vand $v11, $v19, $v23.e2
    vmadh $v30, $v08, $v29.e3
    luv $v18, 0, 112, t8
    vmadh $v30, $v19, $v29.e4
    vand $v00, $v16, $v23.e0
    vmadh $v30, $v09, $v29.e5
    vand $v01, $v16, $v23.e1
    vmadh $v30, $v10, $v29.e6
    vand $v02, $v16, $v23.e2
    vmadh $v30, $v11, $v29.e7
    luv $v19, 0, 120, t8
    lqv $v29, 0, 112, t9
    vmadh $v30, $v16, $v28.e0
    vand $v03, $v17, $v23.e0
    vmadh $v30, $v00, $v28.e1
    vand $v04, $v17, $v23.e1
    vmadh $v30, $v01, $v28.e2
    vand $v05, $v17, $v23.e2
    vmadh $v30, $v02, $v28.e3
    luv $v16, 0, 128, t8
    vmadh $v30, $v17, $v28.e4
    vand $v06, $v18, $v23.e0
    vmadh $v30, $v03, $v28.e5
    vand $v07, $v18, $v23.e1
    vmadh $v30, $v04, $v28.e6
    vand $v08, $v18, $v23.e2
    vmadh $v30, $v05, $v28.e7
    luv $v17, 0, 136, t8
    lqv $v28, 0, 128, t9
    vmadh $v30, $v18, $v29.e0
    vand $v09, $v19, $v23.e0
    vmadh $v30, $v06, $v29.e1
    vand $v10, $v19, $v23.e1
    vmadh $v30, $v07, $v29.e2
    vand $v11, $v19, $v23.e2
    vmadh $v30, $v08, $v29.e3
    luv $v18, 0, 144, t8
    vmadh $v30, $v19, $v29.e4
    vand $v00, $v16, $v23.e0
    vmadh $v30, $v09, $v29.e5
    vand $v01, $v16, $v23.e1
    vmadh $v30, $v10, $v29.e6
    vand $v02, $v16, $v23.e2
    vmadh $v30, $v11, $v29.e7
    luv $v19, 0, 152, t8
    lqv $v29, 0, 144, t9
    vmadh $v30, $v16, $v28.e0
    vand $v03, $v17, $v23.e0
    vmadh $v30, $v00, $v28.e1
    vand $v04, $v17, $v23.e1
    vmadh $v30, $v01, $v28.e2
    vand $v05, $v17, $v23.e2
    vmadh $v30, $v02, $v28.e3
    luv $v16, 0, 160, t8
    vmadh $v30, $v17, $v28.e4
    vand $v06, $v18, $v23.e0
    vmadh $v30, $v03, $v28.e5
    vand $v07, $v18, $v23.e1
    vmadh $v30, $v04, $v28.e6
    vand $v08, $v18, $v23.e2
    vmadh $v30, $v05, $v28.e7
    luv $v17, 0, 168, t8
    lqv $v28, 0, 160, t9
    vmadh $v30, $v18, $v29.e0
    vand $v09, $v19, $v23.e0
    vmadh $v30, $v06, $v29.e1
    vand $v10, $v19, $v23.e1
    vmadh $v30, $v07, $v29.e2
    vand $v11, $v19, $v23.e2
    vmadh $v30, $v08, $v29.e3
    luv $v18, 0, 176, t8
    vmadh $v30, $v19, $v29.e4
    vand $v00, $v16, $v23.e0
    vmadh $v30, $v09, $v29.e5
    vand $v01, $v16, $v23.e1
    vmadh $v30, $v10, $v29.e6
    vand $v02, $v16, $v23.e2
    vmadh $v30, $v11, $v29.e7
    luv $v19, 0, 184, t8
    lqv $v29, 0, 176, t9
    vmadh $v30, $v16, $v28.e0
    vand $v03, $v17, $v23.e0
    vmadh $v30, $v00, $v28.e1
    vand $v04, $v17, $v23.e1
    vmadh $v30, $v01, $v28.e2
    vand $v05, $v17, $v23.e2
    vmadh $v30, $v02, $v28.e3
    luv $v16, 0, 192, t8
    vmadh $v30, $v17, $v28.e4
    vand $v06, $v18, $v23.e0
    vmadh $v30, $v03, $v28.e5
    vand $v07, $v18, $v23.e1
    vmadh $v30, $v04, $v28.e6
    vand $v08, $v18, $v23.e2
    vmadh $v30, $v05, $v28.e7
    luv $v17, 0, 200, t8
    lqv $v28, 0, 192, t9
    vmadh $v30, $v18, $v29.e0
    vand $v09, $v19, $v23.e0
    vmadh $v30, $v06, $v29.e1
    vand $v10, $v19, $v23.e1
    vmadh $v30, $v07, $v29.e2
    vand $v11, $v19, $v23.e2
    vmadh $v30, $v08, $v29.e3
    luv $v18, 0, 208, t8
    vmadh $v30, $v19, $v29.e4
    vand $v00, $v16, $v23.e0
    vmadh $v30, $v09, $v29.e5
    vand $v01, $v16, $v23.e1
    vmadh $v30, $v10, $v29.e6
    vand $v02, $v16, $v23.e2
    vmadh $v30, $v11, $v29.e7
    luv $v19, 0, 216, t8
    lqv $v29, 0, 208, t9
    vmadh $v30, $v16, $v28.e0
    vand $v03, $v17, $v23.e0
    vmadh $v30, $v00, $v28.e1
    vand $v04, $v17, $v23.e1
    vmadh $v30, $v01, $v28.e2
    vand $v05, $v17, $v23.e2
    vmadh $v30, $v02, $v28.e3
    luv $v16, 0, 224, t8
    vmadh $v30, $v17, $v28.e4
    vand $v06, $v18, $v23.e0
    vmadh $v30, $v03, $v28.e5
    vand $v07, $v18, $v23.e1
    vmadh $v30, $v04, $v28.e6
    vand $v08, $v18, $v23.e2
    vmadh $v30, $v05, $v28.e7
    luv $v17, 0, 232, t8
    lqv $v28, 0, 224, t9
    vmadh $v30, $v18, $v29.e0
    vand $v09, $v19, $v23.e0
    vmadh $v30, $v06, $v29.e1
    vand $v10, $v19, $v23.e1
    vmadh $v30, $v07, $v29.e2
    vand $v11, $v19, $v23.e2
    vmadh $v30, $v08, $v29.e3
    luv $v18, 0, 240, t8
    vmadh $v30, $v19, $v29.e4
    vand $v00, $v16, $v23.e0
    vmadh $v30, $v09, $v29.e5
    vand $v01, $v16, $v23.e1
    vmadh $v30, $v10, $v29.e6
    vand $v02, $v16, $v23.e2
    vmadh $v30, $v11, $v29.e7
    luv $v19, 0, 248, t8
    lqv $v29, 0, 240, t9
    vmadh $v30, $v16, $v28.e0
    vand $v03, $v17, $v23.e0
    vmadh $v30, $v00, $v28.e1
    vand $v04, $v17, $v23.e1
    vmadh $v30, $v01, $v28.e2
    vand $v05, $v17, $v23.e2
    vmadh $v30, $v02, $v28.e3
    vmadh $v30, $v17, $v28.e4
    vand $v06, $v18, $v23.e0
    vmadh $v30, $v03, $v28.e5
    vand $v07, $v18, $v23.e1
    vmadh $v30, $v04, $v28.e6
    vand $v08, $v18, $v23.e2
    vmadh $v30, $v05, $v28.e7
    vmadh $v30, $v18, $v29.e0
    vand $v09, $v19, $v23.e0
    vmadh $v30, $v06, $v29.e1
    vand $v10, $v19, $v23.e1
    vmadh $v30, $v07, $v29.e2
    vand $v11, $v19, $v23.e2
    vmadh $v30, $v08, $v29.e3
    vmadh $v30, $v19, $v29.e4
    vmadh $v30, $v09, $v29.e5
    vmadh $v30, $v10, $v29.e6
    vmadh $v30, $v11, $v29.e7
    addiu s1, s1, -1
    bgtz s1, .Lrep
    nop
    # LOOP_END
    vsar $v30, COP2_ACC_MD
    vsar $v31, COP2_ACC_HI
    sqv $v31, 0, 512, zero
    sqv $v30, 0, 528, zero
    vsar $v29, COP2_ACC_LO
    sqv $v29, 0, 544, zero
    mtc0 zero, COP0_SEMAPHORE
    break
    nop

.data
.align 3
.word 0, 0
