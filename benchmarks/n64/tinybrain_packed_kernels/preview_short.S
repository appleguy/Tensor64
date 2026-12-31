# sums of single rows by the top two bits of their weights; formats: ../tinybrain_staged_native/preview_head.py. Written by a scheduler for dual issue.
#include <rsp.inc>
.set noreorder
.text
.balign 32
.globl entry
entry:
    lw s0, 0xfc0(zero)
    lw s1, 0xfc4(zero)
    lw s4, 0xfc8(zero)
    addiu t0, zero, 0x660
    lqv $v30, 0, 0, t0
    addiu s2, zero, 0x680
    addiu s3, zero, 0xb80
    addiu t4, zero, 768
    addiu t6, zero, 0x600
    mtc0 s2, COP0_DMA_SPADDR
    mtc0 s0, COP0_DMA_RAMADDR
    addiu t9, zero, 247
    mtc0 t9, COP0_DMA_READ
row:
    mfc0 t9, COP0_DMA_BUSY
    nop
    bnez t9, row
    nop
    addiu s4, s4, -1
    beqz s4, 1f
    xori s8, s2, 256
    addiu s0, s0, 248
    mtc0 s8, COP0_DMA_SPADDR
    mtc0 s0, COP0_DMA_RAMADDR
    addiu t9, zero, 247
    mtc0 t9, COP0_DMA_READ
1:
    .balign 8
    lpv $v00, 0, 192, s2
    luv $v01, 0, 0, s2
    lqv $v02, 0, -768, t4
    lqv $v03, 0, -736, t4
    lqv $v04, 0, -752, t4
    vand $v05, $v01, $v30.e2
    lqv $v06, 0, -720, t4
    vand $v07, $v01, $v30.e4
    luv $v08, 0, 8, s2
    vand $v09, $v01, $v30.e3
    lqv $v10, 0, -704, t4
    vand $v11, $v01, $v30.e5
    lqv $v12, 0, -672, t4
    lqv $v13, 0, -688, t4
    vand $v14, $v08, $v30.e2
    lqv $v15, 0, -656, t4
    vand $v16, $v08, $v30.e4
    luv $v17, 0, 16, s2
    vand $v18, $v08, $v30.e3
    lqv $v19, 0, -640, t4
    vand $v20, $v08, $v30.e5
    lqv $v21, 0, -608, t4
    vmulf $v31, $v05, $v02
    lqv $v22, 0, -624, t4
    vmacf $v23, $v07, $v03
    lqv $v24, 0, -592, t4
    vmulf $v31, $v09, $v04
    luv $v25, 0, 24, s2
    vmacf $v26, $v11, $v06
    lqv $v27, 0, -576, t4
    vand $v28, $v17, $v30.e2
    lqv $v29, 0, -544, t4
    vand $v01, $v17, $v30.e4
    lqv $v08, 0, -560, t4
    vand $v02, $v17, $v30.e3
    lqv $v05, 0, -528, t4
    vand $v03, $v17, $v30.e5
    lqv $v07, 0, 0, t6
    vmulf $v31, $v14, $v10
    lpv $v04, 0, 200, s2
    vmacf $v09, $v16, $v12
    luv $v06, 0, 32, s2
    vmulf $v31, $v18, $v13
    lqv $v11, 0, -512, t4
    vmacf $v17, $v20, $v15
    lqv $v10, 0, -480, t4
    vand $v14, $v25, $v30.e2
    lqv $v12, 0, -496, t4
    vand $v16, $v25, $v30.e4
    lqv $v13, 0, -464, t4
    vand $v18, $v25, $v30.e3
    vand $v15, $v25, $v30.e5
    vmudm $v20, $v00, $v30.e0
    vmudm $v25, $v00, $v30.e6
    vmulf $v31, $v28, $v19
    vmacf $v00, $v01, $v21
    vmulf $v31, $v02, $v22
    vmacf $v19, $v03, $v24
    luv $v28, 0, 40, s2
    vand $v21, $v06, $v30.e2
    lqv $v01, 0, -448, t4
    vand $v22, $v06, $v30.e4
    vand $v02, $v06, $v30.e3
    vand $v24, $v06, $v30.e5
    vmulf $v31, $v14, $v27
    vmacf $v03, $v16, $v29
    vmulf $v31, $v18, $v08
    lqv $v06, 0, -416, t4
    vmacf $v27, $v15, $v05
    lqv $v14, 0, -432, t4
    vmudh $v31, $v23, $v20.e0
    lqv $v29, 0, -400, t4
    vmadh $v31, $v26, $v20.e1
    luv $v16, 0, 48, s2
    vmadh $v31, $v09, $v20.e2
    lqv $v08, 0, -384, t4
    vmadh $v31, $v17, $v20.e3
    lqv $v18, 0, -352, t4
    vmadh $v31, $v00, $v20.e4
    lqv $v05, 0, -368, t4
    vmadh $v31, $v19, $v20.e5
    lqv $v15, 0, -336, t4
    vmadh $v31, $v03, $v20.e6
    luv $v23, 0, 56, s2
    vmadh $v31, $v27, $v20.e7
    lqv $v26, 0, -320, t4
    vmadh $v31, $v07, $v25
    lqv $v09, 0, -288, t4
    vsar $v17, COP2_ACC_HI
    lqv $v00, 0, -304, t4
    vsar $v19, COP2_ACC_MD
    lqv $v03, 0, -272, t4
    vand $v20, $v28, $v30.e2
    vand $v27, $v28, $v30.e4
    vand $v07, $v28, $v30.e3
    vand $v25, $v28, $v30.e5
    vmulf $v31, $v21, $v11
    vmacf $v28, $v22, $v10
    vmulf $v31, $v02, $v12
    vmacf $v11, $v24, $v13
    lqv $v21, 0, 16, t6
    vand $v10, $v16, $v30.e2
    lpv $v22, 0, 208, s2
    vand $v12, $v16, $v30.e4
    vand $v02, $v16, $v30.e3
    vand $v13, $v16, $v30.e5
    vmulf $v31, $v20, $v01
    vmacf $v24, $v27, $v06
    vmulf $v31, $v07, $v14
    luv $v16, 0, 64, s2
    vmacf $v01, $v25, $v29
    lqv $v20, 0, -256, t4
    vand $v06, $v23, $v30.e2
    lqv $v27, 0, -224, t4
    vand $v14, $v23, $v30.e4
    vand $v07, $v23, $v30.e3
    vand $v29, $v23, $v30.e5
    vmudm $v25, $v04, $v30.e0
    vmudm $v23, $v04, $v30.e6
    vmulf $v31, $v10, $v08
    vmacf $v04, $v12, $v18
    vmulf $v31, $v02, $v05
    vmacf $v08, $v13, $v15
    lqv $v10, 0, -240, t4
    vand $v18, $v16, $v30.e2
    lqv $v12, 0, -208, t4
    vand $v05, $v16, $v30.e4
    vand $v02, $v16, $v30.e3
    vand $v15, $v16, $v30.e5
    vmulf $v31, $v06, $v26
    vmacf $v13, $v14, $v09
    vmulf $v31, $v07, $v00
    luv $v16, 0, 72, s2
    vmacf $v26, $v29, $v03
    lqv $v06, 0, -192, t4
    vmudh $v31, $v28, $v25.e0
    lqv $v09, 0, -160, t4
    vmadh $v31, $v11, $v25.e1
    lqv $v14, 0, -176, t4
    vmadh $v31, $v24, $v25.e2
    lqv $v00, 0, -144, t4
    vmadh $v31, $v01, $v25.e3
    luv $v07, 0, 80, s2
    vmadh $v31, $v04, $v25.e4
    lqv $v03, 0, -128, t4
    vmadh $v31, $v08, $v25.e5
    lqv $v29, 0, -96, t4
    vmadh $v31, $v13, $v25.e6
    lqv $v28, 0, -112, t4
    vmadh $v31, $v26, $v25.e7
    lqv $v11, 0, -80, t4
    vmadh $v31, $v21, $v23
    luv $v24, 0, 88, s2
    vsar $v01, COP2_ACC_HI
    lqv $v04, 0, -64, t4
    vsar $v08, COP2_ACC_MD
    lqv $v13, 0, -32, t4
    nop
    nop
    nop
    vaddc $v25, $v19, $v08
    vadd $v26, $v17, $v01
    lqv $v21, 0, -48, t4
    vand $v23, $v16, $v30.e2
    lqv $v19, 0, -16, t4
    vand $v08, $v16, $v30.e4
    vand $v17, $v16, $v30.e3
    vand $v01, $v16, $v30.e5
    vmulf $v31, $v18, $v20
    vmacf $v16, $v05, $v27
    vmulf $v31, $v02, $v10
    vmacf $v20, $v15, $v12
    lqv $v18, 0, 32, t6
    vand $v27, $v07, $v30.e2
    lpv $v05, 0, 216, s2
    vand $v10, $v07, $v30.e4
    vand $v02, $v07, $v30.e3
    vand $v12, $v07, $v30.e5
    vmulf $v31, $v23, $v06
    vmacf $v15, $v08, $v09
    vmulf $v31, $v17, $v14
    luv $v07, 0, 96, s2
    vmacf $v06, $v01, $v00
    lqv $v23, 0, 0, t4
    vand $v09, $v24, $v30.e2
    lqv $v08, 0, 32, t4
    vand $v14, $v24, $v30.e4
    vand $v17, $v24, $v30.e3
    vand $v00, $v24, $v30.e5
    vmudm $v01, $v22, $v30.e0
    vmudm $v24, $v22, $v30.e6
    vmulf $v31, $v27, $v03
    vmacf $v22, $v10, $v29
    vmulf $v31, $v02, $v28
    vmacf $v03, $v12, $v11
    lqv $v27, 0, 16, t4
    vand $v29, $v07, $v30.e2
    lqv $v10, 0, 48, t4
    vand $v28, $v07, $v30.e4
    vand $v02, $v07, $v30.e3
    vand $v11, $v07, $v30.e5
    vmulf $v31, $v09, $v04
    vmacf $v12, $v14, $v13
    vmulf $v31, $v17, $v21
    luv $v07, 0, 104, s2
    vmacf $v04, $v00, $v19
    lqv $v09, 0, 64, t4
    vmudh $v31, $v16, $v01.e0
    lqv $v13, 0, 96, t4
    vmadh $v31, $v20, $v01.e1
    lqv $v14, 0, 80, t4
    vmadh $v31, $v15, $v01.e2
    lqv $v21, 0, 112, t4
    vmadh $v31, $v06, $v01.e3
    luv $v17, 0, 112, s2
    vmadh $v31, $v22, $v01.e4
    lqv $v19, 0, 128, t4
    vmadh $v31, $v03, $v01.e5
    lqv $v00, 0, 160, t4
    vmadh $v31, $v12, $v01.e6
    lqv $v16, 0, 144, t4
    vmadh $v31, $v04, $v01.e7
    lqv $v20, 0, 176, t4
    vmadh $v31, $v18, $v24
    luv $v15, 0, 120, s2
    vsar $v06, COP2_ACC_HI
    lqv $v22, 0, 192, t4
    vsar $v03, COP2_ACC_MD
    lqv $v12, 0, 224, t4
    vand $v01, $v07, $v30.e2
    vand $v04, $v07, $v30.e4
    vand $v18, $v07, $v30.e3
    vand $v24, $v07, $v30.e5
    vmulf $v31, $v29, $v23
    vmacf $v07, $v28, $v08
    vmulf $v31, $v02, $v27
    vmacf $v23, $v11, $v10
    lqv $v29, 0, 208, t4
    vand $v08, $v17, $v30.e2
    lqv $v28, 0, 240, t4
    vand $v27, $v17, $v30.e4
    vand $v02, $v17, $v30.e3
    vand $v10, $v17, $v30.e5
    vmulf $v31, $v01, $v09
    vmacf $v11, $v04, $v13
    vmulf $v31, $v18, $v14
    lqv $v17, 0, 48, t6
    vmacf $v09, $v24, $v21
    lpv $v01, 0, 224, s2
    vand $v13, $v15, $v30.e2
    luv $v04, 0, 128, s2
    vand $v14, $v15, $v30.e4
    vand $v18, $v15, $v30.e3
    vand $v21, $v15, $v30.e5
    vmudm $v24, $v05, $v30.e0
    vmudm $v15, $v05, $v30.e6
    vmulf $v31, $v08, $v19
    vmacf $v05, $v27, $v00
    vmulf $v31, $v02, $v16
    vmacf $v19, $v10, $v20
    lqv $v08, 0, 256, t4
    vand $v00, $v04, $v30.e2
    lqv $v27, 0, 288, t4
    vand $v16, $v04, $v30.e4
    vand $v02, $v04, $v30.e3
    vand $v20, $v04, $v30.e5
    vmulf $v31, $v13, $v22
    vmacf $v10, $v14, $v12
    vmulf $v31, $v18, $v29
    lqv $v04, 0, 272, t4
    vmacf $v22, $v21, $v28
    lqv $v13, 0, 304, t4
    vmudh $v31, $v07, $v24.e0
    luv $v12, 0, 136, s2
    vmadh $v31, $v23, $v24.e1
    lqv $v14, 0, 320, t4
    vmadh $v31, $v11, $v24.e2
    lqv $v29, 0, 352, t4
    vmadh $v31, $v09, $v24.e3
    lqv $v18, 0, 336, t4
    vmadh $v31, $v05, $v24.e4
    lqv $v28, 0, 368, t4
    vmadh $v31, $v19, $v24.e5
    luv $v21, 0, 144, s2
    vmadh $v31, $v10, $v24.e6
    lqv $v07, 0, 384, t4
    vmadh $v31, $v22, $v24.e7
    lqv $v23, 0, 416, t4
    vmadh $v31, $v17, $v15
    lqv $v11, 0, 400, t4
    vsar $v09, COP2_ACC_HI
    lqv $v05, 0, 432, t4
    vsar $v19, COP2_ACC_MD
    luv $v10, 0, 152, s2
    nop
    nop
    nop
    vaddc $v24, $v03, $v19
    vadd $v22, $v06, $v09
    lqv $v17, 0, 448, t4
    vand $v15, $v12, $v30.e2
    lqv $v03, 0, 480, t4
    vand $v19, $v12, $v30.e4
    vand $v06, $v12, $v30.e3
    vand $v09, $v12, $v30.e5
    vmulf $v31, $v00, $v08
    vmacf $v12, $v16, $v27
    vmulf $v31, $v02, $v04
    vmacf $v08, $v20, $v13
    lqv $v00, 0, 464, t4
    vand $v27, $v21, $v30.e2
    lqv $v16, 0, 496, t4
    vand $v02, $v21, $v30.e4
    vand $v04, $v21, $v30.e3
    vand $v20, $v21, $v30.e5
    vmulf $v31, $v15, $v14
    vmacf $v13, $v19, $v29
    vmulf $v31, $v06, $v18
    lqv $v21, 0, 64, t6
    vmacf $v14, $v09, $v28
    lpv $v15, 0, 232, s2
    vand $v29, $v10, $v30.e2
    luv $v19, 0, 160, s2
    vand $v18, $v10, $v30.e4
    vand $v06, $v10, $v30.e3
    vand $v28, $v10, $v30.e5
    vmudm $v09, $v01, $v30.e0
    vmudm $v10, $v01, $v30.e6
    vmulf $v31, $v27, $v07
    vmacf $v01, $v02, $v23
    vmulf $v31, $v04, $v11
    vmacf $v07, $v20, $v05
    lqv $v27, 0, 512, t4
    vand $v23, $v19, $v30.e2
    lqv $v02, 0, 544, t4
    vand $v11, $v19, $v30.e4
    vand $v04, $v19, $v30.e3
    vand $v05, $v19, $v30.e5
    vmulf $v31, $v29, $v17
    vmacf $v20, $v18, $v03
    vmulf $v31, $v06, $v00
    lqv $v19, 0, 528, t4
    vmacf $v17, $v28, $v16
    lqv $v29, 0, 560, t4
    vmudh $v31, $v12, $v09.e0
    luv $v03, 0, 168, s2
    vmadh $v31, $v08, $v09.e1
    lqv $v18, 0, 576, t4
    vmadh $v31, $v13, $v09.e2
    lqv $v00, 0, 608, t4
    vmadh $v31, $v14, $v09.e3
    lqv $v06, 0, 592, t4
    vmadh $v31, $v01, $v09.e4
    lqv $v16, 0, 624, t4
    vmadh $v31, $v07, $v09.e5
    luv $v28, 0, 176, s2
    vmadh $v31, $v20, $v09.e6
    lqv $v12, 0, 640, t4
    vmadh $v31, $v17, $v09.e7
    lqv $v08, 0, 672, t4
    vmadh $v31, $v21, $v10
    lqv $v13, 0, 656, t4
    vsar $v14, COP2_ACC_HI
    lqv $v01, 0, 688, t4
    vsar $v07, COP2_ACC_MD
    luv $v20, 0, 184, s2
    vand $v09, $v03, $v30.e2
    vand $v17, $v03, $v30.e4
    vand $v21, $v03, $v30.e3
    vand $v10, $v03, $v30.e5
    vmulf $v31, $v23, $v27
    vmacf $v03, $v11, $v02
    vmulf $v31, $v04, $v19
    vmacf $v27, $v05, $v29
    lqv $v23, 0, 704, t4
    vand $v02, $v28, $v30.e2
    lqv $v11, 0, 736, t4
    vand $v04, $v28, $v30.e4
    vand $v19, $v28, $v30.e3
    vand $v05, $v28, $v30.e5
    vmulf $v31, $v09, $v18
    vmacf $v29, $v17, $v00
    vmulf $v31, $v21, $v06
    lqv $v28, 0, 720, t4
    vmacf $v18, $v10, $v16
    lqv $v09, 0, 752, t4
    vand $v00, $v20, $v30.e2
    lqv $v17, 0, 80, t6
    vand $v06, $v20, $v30.e4
    lhu t0, 240(s2)
    vand $v21, $v20, $v30.e3
    vand $v16, $v20, $v30.e5
    vmudm $v10, $v15, $v30.e0
    vmudm $v20, $v15, $v30.e6
    sh t0, 12(s3)
    vmulf $v31, $v02, $v12
    lhu t1, 242(s2)
    vmacf $v15, $v04, $v08
    vmulf $v31, $v19, $v13
    vmacf $v12, $v05, $v01
    vmulf $v31, $v00, $v23
    sh t1, 14(s3)
    vmacf $v02, $v06, $v11
    lhu t2, 244(s2)
    vmulf $v31, $v21, $v28
    vmacf $v08, $v16, $v09
    vmudh $v31, $v03, $v10.e0
    vmadh $v31, $v27, $v10.e1
    sh t2, 16(s3)
    vmadh $v31, $v29, $v10.e2
    vmadh $v31, $v18, $v10.e3
    vmadh $v31, $v15, $v10.e4
    vmadh $v31, $v12, $v10.e5
    vmadh $v31, $v02, $v10.e6
    vmadh $v31, $v08, $v10.e7
    vmadh $v31, $v17, $v20
    vsar $v04, COP2_ACC_HI
    vsar $v13, COP2_ACC_MD
    nop
    nop
    nop
    vaddc $v19, $v07, $v13
    vadd $v01, $v14, $v04
    vaddc $v05, $v25, $v25.q1
    vadd $v23, $v26, $v26.q1
    vaddc $v00, $v24, $v24.q1
    vadd $v11, $v22, $v22.q1
    vaddc $v06, $v19, $v19.q1
    vadd $v28, $v01, $v01.q1
    vaddc $v21, $v05, $v05.h2
    vadd $v09, $v23, $v23.h2
    vaddc $v16, $v00, $v00.h2
    vadd $v03, $v11, $v11.h2
    vaddc $v27, $v06, $v06.h2
    vadd $v29, $v28, $v28.h2
    vaddc $v18, $v21, $v21.e4
    vadd $v15, $v09, $v09.e4
    vaddc $v12, $v16, $v16.e4
    vadd $v02, $v03, $v03.e4
    vaddc $v10, $v27, $v27.e4
    vadd $v08, $v29, $v29.e4
    ssv $v15, 0, 0, s3
    ssv $v18, 0, 2, s3
    ssv $v02, 0, 4, s3
    ssv $v12, 0, 6, s3
    ssv $v08, 0, 8, s3
    ssv $v10, 0, 10, s3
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
