# exact sums of single six-bit rows; formats: ../tinybrain_staged_native/preview_head.py. Written by a scheduler for dual issue.
#include <rsp.inc>
.set noreorder
.text
.balign 32
.globl entry
entry:
    lw s0, 0xfc0(zero)
    lw s1, 0xfc4(zero)
    lw s4, 0xfc8(zero)
    addiu t0, zero, 0x4e0
    lqv $v30, 0, 0, t0
    lqv $v29, 0, 16, t0
    addiu s2, zero, 0x500
    addiu s3, zero, 0xb80
    mtc0 s2, COP0_DMA_SPADDR
    mtc0 s0, COP0_DMA_RAMADDR
    addiu t9, zero, 631
    mtc0 t9, COP0_DMA_READ
row:
    mfc0 t9, COP0_DMA_BUSY
    nop
    bnez t9, row
    nop
    addiu s4, s4, -1
    beqz s4, 1f
    xori s8, s2, 640
    addiu s0, s0, 632
    mtc0 s8, COP0_DMA_SPADDR
    mtc0 s0, COP0_DMA_RAMADDR
    addiu t9, zero, 631
    mtc0 t9, COP0_DMA_READ
1:
    move t0, s2
    addiu t1, s2, 384
    addiu t2, s2, 576
    move t4, zero
    addiu t5, zero, 0x180
    addiu t6, zero, 0x480
    addiu t7, zero, 0xa00
    addiu t3, zero, 6
    .balign 8
chunk:
    lpv $v00, 0, 0, t2
    lqv $v01, 0, 0, t6
    luv $v02, 0, 0, t1
    luv $v03, 0, 0, t0
    vmudm $v04, $v00, $v30.e6
    lpv $v05, 0, 0, t4
    vmudm $v06, $v00, $v29
    lqv $v07, 0, 0, t5
    luv $v08, 0, 8, t0
    vand $v09, $v03, $v30.e0
    lpv $v10, 0, 8, t4
    vand $v11, $v03, $v30.e1
    lqv $v12, 0, 16, t5
    vand $v13, $v02, $v30.e2
    luv $v14, 0, 8, t1
    vand $v15, $v02, $v30.e4
    luv $v16, 0, 16, t0
    vand $v17, $v08, $v30.e0
    lpv $v18, 0, 16, t4
    vand $v19, $v08, $v30.e1
    lqv $v20, 0, 32, t5
    vand $v21, $v02, $v30.e3
    luv $v22, 0, 24, t0
    vand $v23, $v02, $v30.e5
    lpv $v24, 0, 24, t4
    vmulf $v31, $v09, $v05
    lqv $v25, 0, 48, t5
    vmacf $v26, $v11, $v07
    luv $v27, 0, 16, t1
    vmulf $v31, $v13, $v05
    luv $v28, 0, 32, t0
    vmacf $v00, $v15, $v07
    lpv $v03, 0, 32, t4
    vand $v08, $v16, $v30.e0
    lqv $v02, 0, 64, t5
    vand $v09, $v16, $v30.e1
    luv $v11, 0, 40, t0
    vand $v05, $v14, $v30.e2
    lpv $v13, 0, 40, t4
    vand $v07, $v14, $v30.e4
    lqv $v15, 0, 80, t5
    vmulf $v31, $v17, $v10
    vmacf $v16, $v19, $v12
    vmulf $v31, $v21, $v10
    vmacf $v17, $v23, $v12
    luv $v19, 0, 24, t1
    vand $v10, $v22, $v30.e0
    luv $v21, 0, 48, t0
    vand $v12, $v22, $v30.e1
    vand $v23, $v14, $v30.e3
    vand $v22, $v14, $v30.e5
    vmulf $v31, $v08, $v18
    vmacf $v14, $v09, $v20
    vmulf $v31, $v05, $v18
    vmacf $v08, $v07, $v20
    lpv $v09, 0, 48, t4
    vand $v18, $v28, $v30.e0
    lqv $v05, 0, 96, t5
    vand $v20, $v28, $v30.e1
    vand $v07, $v27, $v30.e2
    vand $v28, $v27, $v30.e4
    vmulf $v31, $v10, $v24
    vmacf $v10, $v12, $v25
    vmulf $v31, $v23, $v24
    vmacf $v12, $v22, $v25
    luv $v24, 0, 56, t0
    vmudh $v31, $v26, $v04.e0
    lpv $v23, 0, 56, t4
    vmadh $v31, $v00, $v06.e0
    lqv $v25, 0, 112, t5
    vmadh $v31, $v16, $v04.e1
    vmadh $v31, $v17, $v06.e1
    vmadh $v31, $v14, $v04.e2
    vmadh $v31, $v08, $v06.e2
    vmadh $v31, $v10, $v04.e3
    vmadh $v31, $v12, $v06.e3
    vsar $v22, COP2_ACC_HI
    vsar $v26, COP2_ACC_MD
    vand $v00, $v11, $v30.e0
    vand $v16, $v11, $v30.e1
    vand $v17, $v27, $v30.e3
    sqv $v22, 0, 0, t7
    vand $v14, $v27, $v30.e5
    sqv $v26, 0, 16, t7
    vmulf $v31, $v18, $v03
    vmacf $v08, $v20, $v02
    vmulf $v31, $v07, $v03
    vmacf $v10, $v28, $v02
    vand $v12, $v21, $v30.e0
    vand $v11, $v21, $v30.e1
    vand $v22, $v19, $v30.e2
    vand $v27, $v19, $v30.e4
    vmulf $v31, $v00, $v13
    vmacf $v26, $v16, $v15
    vmulf $v31, $v17, $v13
    vmacf $v18, $v14, $v15
    vand $v20, $v24, $v30.e0
    vand $v03, $v24, $v30.e1
    vand $v07, $v19, $v30.e3
    vand $v02, $v19, $v30.e5
    vmulf $v31, $v12, $v09
    vmacf $v28, $v11, $v05
    vmulf $v31, $v22, $v09
    vmacf $v21, $v27, $v05
    vmulf $v31, $v20, $v23
    vmacf $v00, $v03, $v25
    vmulf $v31, $v07, $v23
    vmacf $v16, $v02, $v25
    vmudh $v31, $v08, $v04.e4
    vmadh $v31, $v10, $v06.e4
    vmadh $v31, $v26, $v04.e5
    vmadh $v31, $v18, $v06.e5
    vmadh $v31, $v28, $v04.e6
    vmadh $v31, $v21, $v06.e6
    vmadh $v31, $v00, $v04.e7
    vmadh $v31, $v16, $v06.e7
    vmadh $v31, $v01, $v04
    vmadh $v31,  $v01, $v04
    vsar $v13, COP2_ACC_HI
    vsar $v17, COP2_ACC_MD
    nop
    nop
    sqv $v13, 0, 32, t7
    sqv $v17, 0, 48, t7
    addiu t0, t0, 64
    addiu t1, t1, 32
    addiu t2, t2, 8
    addiu t4, t4, 64
    addiu t5, t5, 128
    addiu t6, t6, 16
    addiu t3, t3, -1
    bgtz t3, chunk
    addiu t7, t7, 64
    addiu t7, zero, 0xa00
    lqv $v00, 0, 0, t7
    lqv $v01, 0, 16, t7
    lqv $v02, 0, 32, t7
    lqv $v03, 0, 48, t7
    lqv $v04, 0, 64, t7
    vmudn $v31, $v01, $v30.e7
    lqv $v05, 0, 80, t7
    vmadh $v31, $v00, $v30.e7
    lqv $v06, 0, 96, t7
    vmadn $v31, $v03, $v30.e7
    lqv $v07, 0, 112, t7
    vmadh $v31, $v02, $v30.e7
    lqv $v08, 0, 128, t7
    vmadn $v31, $v05, $v30.e7
    lqv $v09, 0, 144, t7
    vmadh $v31, $v04, $v30.e7
    lqv $v10, 0, 160, t7
    vmadn $v31, $v07, $v30.e7
    lqv $v11, 0, 176, t7
    vmadh $v31, $v06, $v30.e7
    lqv $v12, 0, 192, t7
    vsar $v13, COP2_ACC_MD
    lqv $v14, 0, 208, t7
    vsar $v15, COP2_ACC_LO
    lqv $v16, 0, 224, t7
    vmudn $v31, $v09, $v30.e7
    lqv $v17, 0, 240, t7
    vmadh $v31, $v08, $v30.e7
    lqv $v18, 0, 256, t7
    vmadn $v31, $v11, $v30.e7
    lqv $v19, 0, 272, t7
    vmadh $v31, $v10, $v30.e7
    lqv $v20, 0, 288, t7
    vmadn $v31, $v14, $v30.e7
    lqv $v21, 0, 304, t7
    vmadh $v31, $v12, $v30.e7
    lqv $v22, 0, 320, t7
    vmadn $v31, $v17, $v30.e7
    lqv $v23, 0, 336, t7
    vmadh $v31, $v16, $v30.e7
    lqv $v24, 0, 352, t7
    vsar $v25, COP2_ACC_MD
    lqv $v26, 0, 368, t7
    vsar $v27, COP2_ACC_LO
    vmudn $v31, $v19, $v30.e7
    vmadh $v31, $v18, $v30.e7
    vmadn $v31, $v21, $v30.e7
    vmadh $v31, $v20, $v30.e7
    vmadn $v31, $v23, $v30.e7
    vmadh $v31, $v22, $v30.e7
    vmadn $v31, $v26, $v30.e7
    vmadh $v31, $v24, $v30.e7
    vsar $v28, COP2_ACC_MD
    vsar $v01, COP2_ACC_LO
    vaddc $v00, $v15, $v15.q1
    vadd $v03, $v13, $v13.q1
    vaddc $v02, $v27, $v27.q1
    vadd $v05, $v25, $v25.q1
    vaddc $v04, $v01, $v01.q1
    vadd $v07, $v28, $v28.q1
    vaddc $v06, $v00, $v00.h2
    vadd $v09, $v03, $v03.h2
    vaddc $v08, $v02, $v02.h2
    vadd $v11, $v05, $v05.h2
    vaddc $v10, $v04, $v04.h2
    vadd $v14, $v07, $v07.h2
    vaddc $v12, $v06, $v06.e4
    vadd $v17, $v09, $v09.e4
    vaddc $v16, $v08, $v08.e4
    vadd $v19, $v11, $v11.e4
    vaddc $v18, $v10, $v10.e4
    vadd $v21, $v14, $v14.e4
    ssv $v17, 0, 0, s3
    ssv $v12, 0, 2, s3
    ssv $v19, 0, 4, s3
    ssv $v16, 0, 6, s3
    ssv $v21, 0, 8, s3
    ssv $v18, 0, 10, s3
    lhu t0, 624(s2)
    lhu t1, 626(s2)
    lhu t2, 628(s2)
    sh t0, 12(s3)
    sh t1, 14(s3)
    sh t2, 16(s3)
    addiu s3, s3, 24
    bnez s4, row
    move s2, s8
    addiu t0, zero, 0xb80
    subu t9, s3, t0
    addiu t9, t9, -1
    mtc0 t0, COP0_DMA_SPADDR
    mtc0 s1, COP0_DMA_RAMADDR
    mtc0 t9, COP0_DMA_WRITE
last:
    mfc0 t9, COP0_DMA_BUSY
    nop
    bnez t9, last
    nop
    break
    nop
.balign 8

# Author: t64-kernels, Claude Opus 5.6, session 0adf7647-0c74-42ef-8b6b-1d5158d90c6c
