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
    lqv $v01, 0, 768, zero
    lqv $v02, 0, 784, zero
    lqv $v03, 0, 800, zero
    vmulq $v04, $v01, $v02
    vmacq $v08
    vrndp $v12, $v02
    vrndn $v16, $v02
    vmulq $v05, $v01, $v02
    vmacq $v09
    vrndp $v13, $v02
    vrndn $v17, $v02
    vmulq $v06, $v01, $v02
    vmacq $v10
    vrndp $v14, $v02
    vrndn $v18, $v02
    vmulq $v07, $v01, $v02
    vmacq $v11
    vrndp $v15, $v02
    vrndn $v19, $v02
    vmulq $v04, $v01, $v02
    vmacq $v08
    vrndp $v12, $v02
    vrndn $v16, $v02
    vmulq $v05, $v01, $v02
    vmacq $v09
    vrndp $v13, $v02
    vrndn $v17, $v02
    vmulq $v06, $v01, $v02
    vmacq $v10
    vrndp $v14, $v02
    vrndn $v18, $v02
    vmulq $v07, $v01, $v02
    vmacq $v11
    vrndp $v15, $v02
    vrndn $v19, $v02
    vmulq $v04, $v01, $v02
    vmacq $v08
    vrndp $v12, $v02
    vrndn $v16, $v02
    vmulq $v05, $v01, $v02
    vmacq $v09
    vrndp $v13, $v02
    vrndn $v17, $v02
    vmulq $v06, $v01, $v02
    vmacq $v10
    vrndp $v14, $v02
    vrndn $v18, $v02
    vmulq $v07, $v01, $v02
    vmacq $v11
    vrndp $v15, $v02
    vrndn $v19, $v02
    vmulq $v04, $v01, $v02
    vmacq $v08
    vrndp $v12, $v02
    vrndn $v16, $v02
    vmulq $v05, $v01, $v02
    vmacq $v09
    vrndp $v13, $v02
    vrndn $v17, $v02
    vmulq $v06, $v01, $v02
    vmacq $v10
    vrndp $v14, $v02
    vrndn $v18, $v02
    vmulq $v07, $v01, $v02
    vmacq $v11
    vrndp $v15, $v02
    vrndn $v19, $v02
    vmulq $v04, $v01, $v02
    vmacq $v08
    vrndp $v12, $v02
    vrndn $v16, $v02
    vmulq $v05, $v01, $v02
    vmacq $v09
    vrndp $v13, $v02
    vrndn $v17, $v02
    vmulq $v06, $v01, $v02
    vmacq $v10
    vrndp $v14, $v02
    vrndn $v18, $v02
    vmulq $v07, $v01, $v02
    vmacq $v11
    vrndp $v15, $v02
    vrndn $v19, $v02
    vmulq $v04, $v01, $v02
    vmacq $v08
    vrndp $v12, $v02
    vrndn $v16, $v02
    vmulq $v05, $v01, $v02
    vmacq $v09
    vrndp $v13, $v02
    vrndn $v17, $v02
    vmulq $v06, $v01, $v02
    vmacq $v10
    vrndp $v14, $v02
    vrndn $v18, $v02
    vmulq $v07, $v01, $v02
    vmacq $v11
    vrndp $v15, $v02
    vrndn $v19, $v02
    vmulq $v04, $v01, $v02
    vmacq $v08
    vrndp $v12, $v02
    vrndn $v16, $v02
    vmulq $v05, $v01, $v02
    vmacq $v09
    vrndp $v13, $v02
    vrndn $v17, $v02
    vmulq $v06, $v01, $v02
    vmacq $v10
    vrndp $v14, $v02
    vrndn $v18, $v02
    vmulq $v07, $v01, $v02
    vmacq $v11
    vrndp $v15, $v02
    vrndn $v19, $v02
    vmulq $v04, $v01, $v02
    vmacq $v08
    vrndp $v12, $v02
    vrndn $v16, $v02
    vmulq $v05, $v01, $v02
    vmacq $v09
    vrndp $v13, $v02
    vrndn $v17, $v02
    vmulq $v06, $v01, $v02
    vmacq $v10
    vrndp $v14, $v02
    vrndn $v18, $v02
    vmulq $v07, $v01, $v02
    vmacq $v11
    vrndp $v15, $v02
    vrndn $v19, $v02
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
    addiu t0, zero, 0x400
    vmulq $v04, $v01, $v02
    vsar $v05, COP2_ACC_HI
    vsar $v06, COP2_ACC_MD
    vsar $v07, COP2_ACC_LO
    sqv $v04, 0, 0, t0
    sqv $v05, 0, 16, t0
    sqv $v06, 0, 32, t0
    sqv $v07, 0, 48, t0
    vmacq $v04
    vsar $v05, COP2_ACC_HI
    vsar $v06, COP2_ACC_MD
    vsar $v07, COP2_ACC_LO
    sqv $v04, 0, 64, t0
    sqv $v05, 0, 80, t0
    sqv $v06, 0, 96, t0
    sqv $v07, 0, 112, t0
    vmudh $v09, $v03, $v22.e0
    vrndp $v04, $v02
    vsar $v05, COP2_ACC_HI
    vsar $v06, COP2_ACC_MD
    vsar $v07, COP2_ACC_LO
    sqv $v04, 0, 128, t0
    sqv $v05, 0, 144, t0
    sqv $v06, 0, 160, t0
    sqv $v07, 0, 176, t0
    vmudh $v09, $v03, $v22.e0
    vrndn $v04, $v02
    vsar $v05, COP2_ACC_HI
    vsar $v06, COP2_ACC_MD
    vsar $v07, COP2_ACC_LO
    sqv $v04, 0, 192, t0
    sqv $v05, 0, 208, t0
    sqv $v06, 0, 224, t0
    sqv $v07, 0, 240, t0
    vmudh $v09, $v03, $v22.e0
    vrndp16 $v04, $v02
    vsar $v05, COP2_ACC_HI
    vsar $v06, COP2_ACC_MD
    vsar $v07, COP2_ACC_LO
    sqv $v04, 0, 256, t0
    sqv $v05, 0, 272, t0
    sqv $v06, 0, 288, t0
    sqv $v07, 0, 304, t0
    vmudh $v09, $v03, $v22.e0
    vrndn16 $v04, $v02
    vsar $v05, COP2_ACC_HI
    vsar $v06, COP2_ACC_MD
    vsar $v07, COP2_ACC_LO
    sqv $v04, 0, 320, t0
    sqv $v05, 0, 336, t0
    sqv $v06, 0, 352, t0
    sqv $v07, 0, 368, t0
    mtc0 zero, COP0_SEMAPHORE
    break
    nop

.data
.align 3
.word 0, 0
