# 64 row sums of a Q8 band; formats and arithmetic: ../tinybrain_staged_native/value_rsp.py. value_rsp.S with its two sums inlined
# and each tile's weights fetched after the sums that need the one before.
#include <rsp.inc>
.set noreorder
.set noat
.text
.balign 8
.globl entry
    .balign 32
entry:
    lw s0, 0xfc0(zero)
    lw s1, 0xfc4(zero)
    lw s2, 0xfc8(zero)
    sw zero, 0xfc0(zero)
    addiu t0, zero, 0xfe0
    lqv $v31, 0, 0, t0
    addiu s5, zero, 24
    addiu s3, zero, 0xe80
    addiu a0, zero, 0xf90
    addiu s6, zero, 0x980
    addiu t0, zero, 0x880
    mtc0 t0, COP0_DMA_SPADDR
    mtc0 s1, COP0_DMA_RAMADDR
    addiu t9, zero, 1535
    mtc0 t9, COP0_DMA_READ
    vxor $v00, $v00, $v00
    move t1, s3
    addiu t2, zero, 0xf90
clear:
    sqv $v00, 0, 0, t1
    addiu t1, t1, 16
    bne t1, t2, clear
    nop
    vaddc $v00, $v00, $v00
    vadd $v00, $v00, $v00
    mtc0 zero, COP0_DMA_SPADDR
    mtc0 s0, COP0_DMA_RAMADDR
    addiu t9, zero, 1023
    mtc0 t9, COP0_DMA_READ
    addiu s0, s0, 1024
tile:
half:
    mfc0 t9, COP0_DMA_BUSY
    nop
    bnez t9, half
    nop
    addiu t0, zero, 0x400
    mtc0 t0, COP0_DMA_SPADDR
    mtc0 s0, COP0_DMA_RAMADDR
    addiu t9, zero, 1151
    mtc0 t9, COP0_DMA_READ
    addiu t1, zero, 512
    lqv $v00, 0, -256, s6
    lpv $v04, 0, -512, t1
    lpv $v05, 0, -504, t1
    lpv $v06, 0, -496, t1
    lpv $v07, 0, -488, t1
    lpv $v08, 0, -480, t1
    lpv $v09, 0, -472, t1
    vmudh $v30, $v04, $v00.e0
    lpv $v10, 0, -464, t1
    vmadh $v30, $v05, $v00.e1
    lpv $v11, 0, -456, t1
    vmadh $v30, $v06, $v00.e2
    lqv $v01, 0, -240, s6
    vmadh $v30, $v07, $v00.e3
    lpv $v12, 0, -448, t1
    vmadh $v30, $v08, $v00.e4
    lpv $v04, 0, -440, t1
    vmadh $v30, $v09, $v00.e5
    lpv $v05, 0, -432, t1
    vmadh $v30, $v10, $v00.e6
    lpv $v06, 0, -424, t1
    vmadh $v30, $v11, $v00.e7
    lpv $v07, 0, -416, t1
    lpv $v08, 0, -408, t1
    vmadh $v30, $v12, $v01.e0
    lpv $v09, 0, -400, t1
    vmadh $v30, $v04, $v01.e1
    lpv $v10, 0, -392, t1
    vmadh $v30, $v05, $v01.e2
    lqv $v02, 0, -224, s6
    vmadh $v30, $v06, $v01.e3
    lpv $v11, 0, -384, t1
    vmadh $v30, $v07, $v01.e4
    lpv $v12, 0, -376, t1
    vmadh $v30, $v08, $v01.e5
    lpv $v04, 0, -368, t1
    vmadh $v30, $v09, $v01.e6
    lpv $v05, 0, -360, t1
    vmadh $v30, $v10, $v01.e7
    lpv $v06, 0, -352, t1
    lpv $v07, 0, -344, t1
    vmadh $v30, $v11, $v02.e0
    lpv $v08, 0, -336, t1
    vmadh $v30, $v12, $v02.e1
    lpv $v09, 0, -328, t1
    vmadh $v30, $v04, $v02.e2
    lqv $v03, 0, -208, s6
    vmadh $v30, $v05, $v02.e3
    lpv $v10, 0, -320, t1
    vmadh $v30, $v06, $v02.e4
    lpv $v11, 0, -312, t1
    vmadh $v30, $v07, $v02.e5
    lpv $v12, 0, -304, t1
    vmadh $v30, $v08, $v02.e6
    lpv $v04, 0, -296, t1
    vmadh $v30, $v09, $v02.e7
    lpv $v05, 0, -288, t1
    lpv $v06, 0, -280, t1
    vmadh $v30, $v10, $v03.e0
    lpv $v07, 0, -272, t1
    vmadh $v30, $v11, $v03.e1
    lpv $v08, 0, -264, t1
    vmadh $v30, $v12, $v03.e2
    lqv $v00, 0, -192, s6
    vmadh $v30, $v04, $v03.e3
    lpv $v09, 0, -256, t1
    vmadh $v30, $v05, $v03.e4
    lpv $v10, 0, -248, t1
    vmadh $v30, $v06, $v03.e5
    lpv $v11, 0, -240, t1
    vmadh $v30, $v07, $v03.e6
    lpv $v12, 0, -232, t1
    vmadh $v30, $v08, $v03.e7
    lpv $v04, 0, -224, t1
    lpv $v05, 0, -216, t1
    vsar $v21, COP2_ACC_HI
    lpv $v06, 0, -208, t1
    vsar $v22, COP2_ACC_MD
    lpv $v07, 0, -200, t1
    vmudh $v30, $v09, $v00.e0
    lqv $v01, 0, -176, s6
    vmadh $v30, $v10, $v00.e1
    lpv $v08, 0, -192, t1
    vmadh $v30, $v11, $v00.e2
    lpv $v09, 0, -184, t1
    vmadh $v30, $v12, $v00.e3
    lpv $v10, 0, -176, t1
    vmadh $v30, $v04, $v00.e4
    lpv $v11, 0, -168, t1
    vmadh $v30, $v05, $v00.e5
    lpv $v12, 0, -160, t1
    vmadh $v30, $v06, $v00.e6
    lpv $v04, 0, -152, t1
    vmadh $v30, $v07, $v00.e7
    lpv $v05, 0, -144, t1
    vmadh $v30, $v08, $v01.e0
    lpv $v06, 0, -136, t1
    vmadh $v30, $v09, $v01.e1
    lqv $v02, 0, -160, s6
    vmadh $v30, $v10, $v01.e2
    lpv $v07, 0, -128, t1
    vmadh $v30, $v11, $v01.e3
    lpv $v08, 0, -120, t1
    vmadh $v30, $v12, $v01.e4
    lpv $v09, 0, -112, t1
    vmadh $v30, $v04, $v01.e5
    lpv $v10, 0, -104, t1
    vmadh $v30, $v05, $v01.e6
    lpv $v11, 0, -96, t1
    vmadh $v30, $v06, $v01.e7
    lpv $v12, 0, -88, t1
    vmadh $v30, $v07, $v02.e0
    lpv $v04, 0, -80, t1
    vmadh $v30, $v08, $v02.e1
    lpv $v05, 0, -72, t1
    vmadh $v30, $v09, $v02.e2
    lqv $v03, 0, -144, s6
    vmadh $v30, $v10, $v02.e3
    lpv $v06, 0, -64, t1
    vmadh $v30, $v11, $v02.e4
    lpv $v07, 0, -56, t1
    vmadh $v30, $v12, $v02.e5
    lpv $v08, 0, -48, t1
    lpv $v09, 0, -40, t1
    vmadh $v30, $v04, $v02.e6
    lpv $v10, 0, -32, t1
    vmadh $v30, $v05, $v02.e7
    lpv $v11, 0, -24, t1
    vmadh $v30, $v06, $v03.e0
    lpv $v12, 0, -16, t1
    vmadh $v30, $v07, $v03.e1
    lpv $v04, 0, -8, t1
    vmadh $v30, $v08, $v03.e2
    lqv $v00, 0, -128, s6
    vmadh $v30, $v09, $v03.e3
    lpv $v05, 0, 0, t1
    vmadh $v30, $v10, $v03.e4
    lpv $v06, 0, 8, t1
    vmadh $v30, $v11, $v03.e5
    lpv $v07, 0, 16, t1
    lpv $v08, 0, 24, t1
    vmadh $v30, $v12, $v03.e6
    lpv $v09, 0, 32, t1
    vmadh $v30, $v04, $v03.e7
    lpv $v10, 0, 40, t1
    vsar $v23, COP2_ACC_HI
    lpv $v11, 0, 48, t1
    vsar $v24, COP2_ACC_MD
    lpv $v12, 0, 56, t1
    vmudh $v30, $v05, $v00.e0
    lqv $v01, 0, -112, s6
    vmadh $v30, $v06, $v00.e1
    lpv $v04, 0, 64, t1
    vmadh $v30, $v07, $v00.e2
    lpv $v05, 0, 72, t1
    vmadh $v30, $v08, $v00.e3
    lpv $v06, 0, 80, t1
    vmadh $v30, $v09, $v00.e4
    lpv $v07, 0, 88, t1
    vmadh $v30, $v10, $v00.e5
    lpv $v08, 0, 96, t1
    vmadh $v30, $v11, $v00.e6
    lpv $v09, 0, 104, t1
    vmadh $v30, $v12, $v00.e7
    lpv $v10, 0, 112, t1
    vmadh $v30, $v04, $v01.e0
    lpv $v11, 0, 120, t1
    vmadh $v30, $v05, $v01.e1
    lqv $v02, 0, -96, s6
    vmadh $v30, $v06, $v01.e2
    lpv $v12, 0, 128, t1
    vmadh $v30, $v07, $v01.e3
    lpv $v04, 0, 136, t1
    vmadh $v30, $v08, $v01.e4
    lpv $v05, 0, 144, t1
    vmadh $v30, $v09, $v01.e5
    lpv $v06, 0, 152, t1
    vmadh $v30, $v10, $v01.e6
    lpv $v07, 0, 160, t1
    vmadh $v30, $v11, $v01.e7
    lpv $v08, 0, 168, t1
    vmadh $v30, $v12, $v02.e0
    lpv $v09, 0, 176, t1
    vmadh $v30, $v04, $v02.e1
    lpv $v10, 0, 184, t1
    vmadh $v30, $v05, $v02.e2
    lqv $v03, 0, -80, s6
    vmadh $v30, $v06, $v02.e3
    lpv $v11, 0, 192, t1
    lpv $v12, 0, 200, t1
    vmadh $v30, $v07, $v02.e4
    lpv $v04, 0, 208, t1
    vmadh $v30, $v08, $v02.e5
    lpv $v05, 0, 216, t1
    vmadh $v30, $v09, $v02.e6
    lpv $v06, 0, 224, t1
    vmadh $v30, $v10, $v02.e7
    lpv $v07, 0, 232, t1
    vmadh $v30, $v11, $v03.e0
    lpv $v08, 0, 240, t1
    vmadh $v30, $v12, $v03.e1
    lpv $v09, 0, 248, t1
    vmadh $v30, $v04, $v03.e2
    lqv $v00, 0, -64, s6
    vmadh $v30, $v05, $v03.e3
    lpv $v10, 0, 256, t1
    lpv $v11, 0, 264, t1
    vmadh $v30, $v06, $v03.e4
    lpv $v12, 0, 272, t1
    vmadh $v30, $v07, $v03.e5
    lpv $v04, 0, 280, t1
    vmadh $v30, $v08, $v03.e6
    lpv $v05, 0, 288, t1
    vmadh $v30, $v09, $v03.e7
    lpv $v06, 0, 296, t1
    vsar $v25, COP2_ACC_HI
    lpv $v07, 0, 304, t1
    vsar $v26, COP2_ACC_MD
    lpv $v08, 0, 312, t1
    vmudh $v30, $v10, $v00.e0
    lqv $v01, 0, -48, s6
    vmadh $v30, $v11, $v00.e1
    lpv $v09, 0, 320, t1
    vmadh $v30, $v12, $v00.e2
    lpv $v10, 0, 328, t1
    vmadh $v30, $v04, $v00.e3
    lpv $v11, 0, 336, t1
    vmadh $v30, $v05, $v00.e4
    lpv $v12, 0, 344, t1
    vmadh $v30, $v06, $v00.e5
    lpv $v04, 0, 352, t1
    vmadh $v30, $v07, $v00.e6
    lpv $v05, 0, 360, t1
    vmadh $v30, $v08, $v00.e7
    lpv $v06, 0, 368, t1
    vmadh $v30, $v09, $v01.e0
    lpv $v07, 0, 376, t1
    vmadh $v30, $v10, $v01.e1
    lqv $v02, 0, -32, s6
    vmadh $v30, $v11, $v01.e2
    lpv $v08, 0, 384, t1
    vmadh $v30, $v12, $v01.e3
    lpv $v09, 0, 392, t1
    vmadh $v30, $v04, $v01.e4
    lpv $v10, 0, 400, t1
    vmadh $v30, $v05, $v01.e5
    lpv $v11, 0, 408, t1
    vmadh $v30, $v06, $v01.e6
    lpv $v12, 0, 416, t1
    vmadh $v30, $v07, $v01.e7
    lpv $v04, 0, 424, t1
    vmadh $v30, $v08, $v02.e0
    lpv $v05, 0, 432, t1
    vmadh $v30, $v09, $v02.e1
    lpv $v06, 0, 440, t1
    lqv $v03, 0, -16, s6
    vmadh $v30, $v10, $v02.e2
    lpv $v07, 0, 448, t1
    vmadh $v30, $v11, $v02.e3
    lpv $v08, 0, 456, t1
    vmadh $v30, $v12, $v02.e4
    lpv $v09, 0, 464, t1
    vmadh $v30, $v04, $v02.e5
    lpv $v10, 0, 472, t1
    vmadh $v30, $v05, $v02.e6
    lpv $v11, 0, 480, t1
    vmadh $v30, $v06, $v02.e7
    lpv $v12, 0, 488, t1
    vmadh $v30, $v07, $v03.e0
    lpv $v04, 0, 496, t1
    vmadh $v30, $v08, $v03.e1
    lpv $v05, 0, 504, t1
    vmadh $v30, $v09, $v03.e2
    vmadh $v30, $v10, $v03.e3
    vmadh $v30, $v11, $v03.e4
    vmadh $v30, $v12, $v03.e5
    vmadh $v30, $v04, $v03.e6
    vmadh $v30, $v05, $v03.e7
    vsar $v27, COP2_ACC_HI
    vsar $v28, COP2_ACC_MD
    addiu s6, s6, 256
    addiu s5, s5, -1
whole:
    mfc0 t9, COP0_DMA_BUSY
    nop
    bnez t9, whole
    nop
    addiu t1, zero, 1536
    lqv $v00, 0, -256, s6
    lpv $v04, 0, -512, t1
    lpv $v05, 0, -504, t1
    lpv $v06, 0, -496, t1
    lpv $v07, 0, -488, t1
    lpv $v08, 0, -480, t1
    lpv $v09, 0, -472, t1
    vmudh $v30, $v04, $v00.e0
    lpv $v10, 0, -464, t1
    vmadh $v30, $v05, $v00.e1
    lpv $v11, 0, -456, t1
    vmadh $v30, $v06, $v00.e2
    lqv $v01, 0, -240, s6
    vmadh $v30, $v07, $v00.e3
    lpv $v12, 0, -448, t1
    vmadh $v30, $v08, $v00.e4
    lpv $v04, 0, -440, t1
    vmadh $v30, $v09, $v00.e5
    lpv $v05, 0, -432, t1
    vmadh $v30, $v10, $v00.e6
    lpv $v06, 0, -424, t1
    vmadh $v30, $v11, $v00.e7
    lpv $v07, 0, -416, t1
    lpv $v08, 0, -408, t1
    vmadh $v30, $v12, $v01.e0
    lpv $v09, 0, -400, t1
    vmadh $v30, $v04, $v01.e1
    lpv $v10, 0, -392, t1
    vmadh $v30, $v05, $v01.e2
    lqv $v02, 0, -224, s6
    vmadh $v30, $v06, $v01.e3
    lpv $v11, 0, -384, t1
    vmadh $v30, $v07, $v01.e4
    lpv $v12, 0, -376, t1
    vmadh $v30, $v08, $v01.e5
    lpv $v04, 0, -368, t1
    vmadh $v30, $v09, $v01.e6
    lpv $v05, 0, -360, t1
    vmadh $v30, $v10, $v01.e7
    lpv $v06, 0, -352, t1
    lpv $v07, 0, -344, t1
    vmadh $v30, $v11, $v02.e0
    lpv $v08, 0, -336, t1
    vmadh $v30, $v12, $v02.e1
    lpv $v09, 0, -328, t1
    vmadh $v30, $v04, $v02.e2
    lqv $v03, 0, -208, s6
    vmadh $v30, $v05, $v02.e3
    lpv $v10, 0, -320, t1
    vmadh $v30, $v06, $v02.e4
    lpv $v11, 0, -312, t1
    vmadh $v30, $v07, $v02.e5
    lpv $v12, 0, -304, t1
    vmadh $v30, $v08, $v02.e6
    lpv $v04, 0, -296, t1
    vmadh $v30, $v09, $v02.e7
    lpv $v05, 0, -288, t1
    lpv $v06, 0, -280, t1
    vmadh $v30, $v10, $v03.e0
    lpv $v07, 0, -272, t1
    vmadh $v30, $v11, $v03.e1
    lpv $v08, 0, -264, t1
    vmadh $v30, $v12, $v03.e2
    lqv $v00, 0, -192, s6
    vmadh $v30, $v04, $v03.e3
    lpv $v09, 0, -256, t1
    vmadh $v30, $v05, $v03.e4
    lpv $v10, 0, -248, t1
    vmadh $v30, $v06, $v03.e5
    lpv $v11, 0, -240, t1
    vmadh $v30, $v07, $v03.e6
    lpv $v12, 0, -232, t1
    vmadh $v30, $v08, $v03.e7
    lpv $v04, 0, -224, t1
    lpv $v05, 0, -216, t1
    vsar $v13, COP2_ACC_HI
    lpv $v06, 0, -208, t1
    vsar $v14, COP2_ACC_MD
    lpv $v07, 0, -200, t1
    vmudh $v30, $v09, $v00.e0
    lqv $v01, 0, -176, s6
    vmadh $v30, $v10, $v00.e1
    lpv $v08, 0, -192, t1
    vmadh $v30, $v11, $v00.e2
    lpv $v09, 0, -184, t1
    vmadh $v30, $v12, $v00.e3
    lpv $v10, 0, -176, t1
    vmadh $v30, $v04, $v00.e4
    lpv $v11, 0, -168, t1
    vmadh $v30, $v05, $v00.e5
    lpv $v12, 0, -160, t1
    vmadh $v30, $v06, $v00.e6
    lpv $v04, 0, -152, t1
    vmadh $v30, $v07, $v00.e7
    lpv $v05, 0, -144, t1
    vmadh $v30, $v08, $v01.e0
    lpv $v06, 0, -136, t1
    vmadh $v30, $v09, $v01.e1
    lqv $v02, 0, -160, s6
    vmadh $v30, $v10, $v01.e2
    lpv $v07, 0, -128, t1
    vmadh $v30, $v11, $v01.e3
    lpv $v08, 0, -120, t1
    vmadh $v30, $v12, $v01.e4
    lpv $v09, 0, -112, t1
    vmadh $v30, $v04, $v01.e5
    lpv $v10, 0, -104, t1
    vmadh $v30, $v05, $v01.e6
    lpv $v11, 0, -96, t1
    vmadh $v30, $v06, $v01.e7
    lpv $v12, 0, -88, t1
    vmadh $v30, $v07, $v02.e0
    lpv $v04, 0, -80, t1
    vmadh $v30, $v08, $v02.e1
    lpv $v05, 0, -72, t1
    vmadh $v30, $v09, $v02.e2
    lqv $v03, 0, -144, s6
    vmadh $v30, $v10, $v02.e3
    lpv $v06, 0, -64, t1
    vmadh $v30, $v11, $v02.e4
    lpv $v07, 0, -56, t1
    vmadh $v30, $v12, $v02.e5
    lpv $v08, 0, -48, t1
    lpv $v09, 0, -40, t1
    vmadh $v30, $v04, $v02.e6
    lpv $v10, 0, -32, t1
    vmadh $v30, $v05, $v02.e7
    lpv $v11, 0, -24, t1
    vmadh $v30, $v06, $v03.e0
    lpv $v12, 0, -16, t1
    vmadh $v30, $v07, $v03.e1
    lpv $v04, 0, -8, t1
    vmadh $v30, $v08, $v03.e2
    lqv $v00, 0, -128, s6
    vmadh $v30, $v09, $v03.e3
    lpv $v05, 0, 0, t1
    vmadh $v30, $v10, $v03.e4
    lpv $v06, 0, 8, t1
    vmadh $v30, $v11, $v03.e5
    lpv $v07, 0, 16, t1
    lpv $v08, 0, 24, t1
    vmadh $v30, $v12, $v03.e6
    lpv $v09, 0, 32, t1
    vmadh $v30, $v04, $v03.e7
    lpv $v10, 0, 40, t1
    vsar $v15, COP2_ACC_HI
    lpv $v11, 0, 48, t1
    vsar $v16, COP2_ACC_MD
    lpv $v12, 0, 56, t1
    vmudh $v30, $v05, $v00.e0
    lqv $v01, 0, -112, s6
    vmadh $v30, $v06, $v00.e1
    lpv $v04, 0, 64, t1
    vmadh $v30, $v07, $v00.e2
    lpv $v05, 0, 72, t1
    vmadh $v30, $v08, $v00.e3
    lpv $v06, 0, 80, t1
    vmadh $v30, $v09, $v00.e4
    lpv $v07, 0, 88, t1
    vmadh $v30, $v10, $v00.e5
    lpv $v08, 0, 96, t1
    vmadh $v30, $v11, $v00.e6
    lpv $v09, 0, 104, t1
    vmadh $v30, $v12, $v00.e7
    lpv $v10, 0, 112, t1
    vmadh $v30, $v04, $v01.e0
    lpv $v11, 0, 120, t1
    vmadh $v30, $v05, $v01.e1
    lqv $v02, 0, -96, s6
    vmadh $v30, $v06, $v01.e2
    lpv $v12, 0, 128, t1
    vmadh $v30, $v07, $v01.e3
    lpv $v04, 0, 136, t1
    vmadh $v30, $v08, $v01.e4
    lpv $v05, 0, 144, t1
    vmadh $v30, $v09, $v01.e5
    lpv $v06, 0, 152, t1
    vmadh $v30, $v10, $v01.e6
    lpv $v07, 0, 160, t1
    vmadh $v30, $v11, $v01.e7
    lpv $v08, 0, 168, t1
    vmadh $v30, $v12, $v02.e0
    lpv $v09, 0, 176, t1
    vmadh $v30, $v04, $v02.e1
    lpv $v10, 0, 184, t1
    vmadh $v30, $v05, $v02.e2
    lqv $v03, 0, -80, s6
    vmadh $v30, $v06, $v02.e3
    lpv $v11, 0, 192, t1
    lpv $v12, 0, 200, t1
    vmadh $v30, $v07, $v02.e4
    lpv $v04, 0, 208, t1
    vmadh $v30, $v08, $v02.e5
    lpv $v05, 0, 216, t1
    vmadh $v30, $v09, $v02.e6
    lpv $v06, 0, 224, t1
    vmadh $v30, $v10, $v02.e7
    lpv $v07, 0, 232, t1
    vmadh $v30, $v11, $v03.e0
    lpv $v08, 0, 240, t1
    vmadh $v30, $v12, $v03.e1
    lpv $v09, 0, 248, t1
    vmadh $v30, $v04, $v03.e2
    lqv $v00, 0, -64, s6
    vmadh $v30, $v05, $v03.e3
    lpv $v10, 0, 256, t1
    lpv $v11, 0, 264, t1
    vmadh $v30, $v06, $v03.e4
    lpv $v12, 0, 272, t1
    vmadh $v30, $v07, $v03.e5
    lpv $v04, 0, 280, t1
    vmadh $v30, $v08, $v03.e6
    lpv $v05, 0, 288, t1
    vmadh $v30, $v09, $v03.e7
    lpv $v06, 0, 296, t1
    vsar $v17, COP2_ACC_HI
    lpv $v07, 0, 304, t1
    vsar $v18, COP2_ACC_MD
    lpv $v08, 0, 312, t1
    vmudh $v30, $v10, $v00.e0
    lqv $v01, 0, -48, s6
    vmadh $v30, $v11, $v00.e1
    lpv $v09, 0, 320, t1
    vmadh $v30, $v12, $v00.e2
    lpv $v10, 0, 328, t1
    vmadh $v30, $v04, $v00.e3
    lpv $v11, 0, 336, t1
    vmadh $v30, $v05, $v00.e4
    lpv $v12, 0, 344, t1
    vmadh $v30, $v06, $v00.e5
    lpv $v04, 0, 352, t1
    vmadh $v30, $v07, $v00.e6
    lpv $v05, 0, 360, t1
    vmadh $v30, $v08, $v00.e7
    lpv $v06, 0, 368, t1
    vmadh $v30, $v09, $v01.e0
    lpv $v07, 0, 376, t1
    vmadh $v30, $v10, $v01.e1
    lqv $v02, 0, -32, s6
    vmadh $v30, $v11, $v01.e2
    lpv $v08, 0, 384, t1
    vmadh $v30, $v12, $v01.e3
    lpv $v09, 0, 392, t1
    vmadh $v30, $v04, $v01.e4
    lpv $v10, 0, 400, t1
    vmadh $v30, $v05, $v01.e5
    lpv $v11, 0, 408, t1
    vmadh $v30, $v06, $v01.e6
    lpv $v12, 0, 416, t1
    vmadh $v30, $v07, $v01.e7
    lpv $v04, 0, 424, t1
    vmadh $v30, $v08, $v02.e0
    lpv $v05, 0, 432, t1
    vmadh $v30, $v09, $v02.e1
    lpv $v06, 0, 440, t1
    lqv $v03, 0, -16, s6
    vmadh $v30, $v10, $v02.e2
    lpv $v07, 0, 448, t1
    vmadh $v30, $v11, $v02.e3
    lpv $v08, 0, 456, t1
    vmadh $v30, $v12, $v02.e4
    lpv $v09, 0, 464, t1
    vmadh $v30, $v04, $v02.e5
    lpv $v10, 0, 472, t1
    vmadh $v30, $v05, $v02.e6
    lpv $v11, 0, 480, t1
    vmadh $v30, $v06, $v02.e7
    lpv $v12, 0, 488, t1
    vmadh $v30, $v07, $v03.e0
    lpv $v04, 0, 496, t1
    vmadh $v30, $v08, $v03.e1
    lpv $v05, 0, 504, t1
    vmadh $v30, $v09, $v03.e2
    vmadh $v30, $v10, $v03.e3
    vmadh $v30, $v11, $v03.e4
    vmadh $v30, $v12, $v03.e5
    vmadh $v30, $v04, $v03.e6
    vmadh $v30, $v05, $v03.e7
    vsar $v19, COP2_ACC_HI
    vsar $v20, COP2_ACC_MD
    addiu s6, s6, 256
    beqz s5, 1f
    addiu s0, s0, 1152
    mtc0 zero, COP0_DMA_SPADDR
    mtc0 s0, COP0_DMA_RAMADDR
    addiu t9, zero, 1023
    mtc0 t9, COP0_DMA_READ
    addiu s0, s0, 1024
1:
    addiu t0, zero, 0x800
    lqv $v00, 0, 0, a0
    lqv $v01, 0, 0, t0
    lqv $v02, 0, 16, t0
    lqv $v03, 0, 32, t0
    lqv $v04, 0, 48, t0
    vand $v05, $v01, $v31.e0
    vand $v06, $v02, $v31.e0
    vand $v07, $v03, $v31.e0
    vand $v08, $v04, $v31.e0
    vmudn $v30, $v05, $v31.e1
    vmadl $v09, $v01, $v31.e1
    vmudn $v30, $v06, $v31.e1
    vmadl $v10, $v02, $v31.e1
    vmudn $v30, $v07, $v31.e1
    vmadl $v11, $v03, $v31.e1
    vmudn $v30, $v08, $v31.e1
    vmadl $v12, $v04, $v31.e1
    vadd $v29, $v09, $v31.e2
    vadd $v05, $v10, $v31.e2
    vadd $v01, $v11, $v31.e2
    vadd $v06, $v12, $v31.e2
    vadd $v02, $v29, $v29
    vadd $v07, $v05, $v05
    vadd $v03, $v01, $v01
    vadd $v08, $v06, $v06
    vadd $v04, $v09, $v31.e3
    vadd $v29, $v10, $v31.e3
    vadd $v05, $v11, $v31.e3
    vadd $v01, $v12, $v31.e3
    vge $v06, $v02, $v04
    vge $v02, $v07, $v29
    vge $v04, $v03, $v05
    vge $v07, $v08, $v01
    vadd $v29, $v06, $v06
    vadd $v03, $v02, $v02
    vadd $v05, $v04, $v04
    vadd $v08, $v07, $v07
    vadd $v01, $v09, $v31.e4
    vadd $v06, $v10, $v31.e4
    vadd $v02, $v11, $v31.e4
    vadd $v04, $v12, $v31.e4
    vge $v07, $v29, $v01
    vge $v29, $v03, $v06
    vge $v01, $v05, $v02
    vge $v03, $v08, $v04
    vadd $v06, $v07, $v07
    vadd $v05, $v29, $v29
    vadd $v02, $v01, $v01
    vadd $v08, $v03, $v03
    vadd $v04, $v09, $v31.e5
    vadd $v07, $v10, $v31.e5
    vadd $v29, $v11, $v31.e5
    vadd $v01, $v12, $v31.e5
    vge $v03, $v06, $v04
    vge $v06, $v05, $v07
    vge $v04, $v02, $v29
    vge $v05, $v08, $v01
    vadd $v07, $v03, $v03
    vadd $v02, $v06, $v06
    vadd $v29, $v04, $v04
    vadd $v08, $v05, $v05
    vadd $v01, $v09, $v31.e6
    vadd $v03, $v10, $v31.e6
    vadd $v06, $v11, $v31.e6
    vadd $v04, $v12, $v31.e6
    vge $v05, $v07, $v01
    vge $v09, $v02, $v03
    vge $v10, $v29, $v06
    vge $v11, $v08, $v04
    vmudl $v12, $v05, $v00.e0
    vmudl $v07, $v09, $v00.e1
    vmudl $v01, $v10, $v00.e2
    vmudl $v02, $v11, $v00.e3
    vmudn $v03, $v05, $v00.e0
    vmudn $v29, $v09, $v00.e1
    vmudn $v06, $v10, $v00.e2
    vmudn $v08, $v11, $v00.e3
    vmudn $v30, $v22, $v12
    vmadh $v30, $v21, $v12
    vmadn $v30, $v03, $v21
    vmadl $v30, $v22, $v03
    vmadn $v30, $v24, $v07
    vmadh $v30, $v23, $v07
    vmadn $v30, $v29, $v23
    vmadl $v30, $v24, $v29
    vmadn $v30, $v26, $v01
    vmadh $v30, $v25, $v01
    vmadn $v30, $v06, $v25
    vmadl $v30, $v26, $v06
    vmadn $v30, $v28, $v02
    vmadh $v30, $v27, $v02
    vmadn $v30, $v08, $v27
    vmadl $v30, $v28, $v08
    vsar $v21, COP2_ACC_HI
    vsar $v22, COP2_ACC_MD
    lqv $v00, 0, 0, a0
    lqv $v01, 0, 64, t0
    lqv $v02, 0, 80, t0
    lqv $v03, 0, 96, t0
    lqv $v04, 0, 112, t0
    vand $v05, $v01, $v31.e0
    vand $v06, $v02, $v31.e0
    vand $v07, $v03, $v31.e0
    vand $v08, $v04, $v31.e0
    vmudn $v30, $v05, $v31.e1
    vmadl $v09, $v01, $v31.e1
    vmudn $v30, $v06, $v31.e1
    vmadl $v10, $v02, $v31.e1
    vmudn $v30, $v07, $v31.e1
    vmadl $v11, $v03, $v31.e1
    vmudn $v30, $v08, $v31.e1
    vmadl $v12, $v04, $v31.e1
    vadd $v29, $v09, $v31.e2
    vadd $v23, $v10, $v31.e2
    vadd $v24, $v11, $v31.e2
    vadd $v25, $v12, $v31.e2
    vadd $v26, $v29, $v29
    vadd $v27, $v23, $v23
    vadd $v28, $v24, $v24
    vadd $v05, $v25, $v25
    vadd $v01, $v09, $v31.e3
    vadd $v06, $v10, $v31.e3
    vadd $v02, $v11, $v31.e3
    vadd $v07, $v12, $v31.e3
    vge $v03, $v26, $v01
    vge $v08, $v27, $v06
    vge $v04, $v28, $v02
    vge $v29, $v05, $v07
    vadd $v23, $v03, $v03
    vadd $v24, $v08, $v08
    vadd $v25, $v04, $v04
    vadd $v26, $v29, $v29
    vadd $v01, $v09, $v31.e4
    vadd $v27, $v10, $v31.e4
    vadd $v06, $v11, $v31.e4
    vadd $v28, $v12, $v31.e4
    vge $v02, $v23, $v01
    vge $v05, $v24, $v27
    vge $v07, $v25, $v06
    vge $v03, $v26, $v28
    vadd $v08, $v02, $v02
    vadd $v04, $v05, $v05
    vadd $v29, $v07, $v07
    vadd $v23, $v03, $v03
    vadd $v01, $v09, $v31.e5
    vadd $v24, $v10, $v31.e5
    vadd $v27, $v11, $v31.e5
    vadd $v25, $v12, $v31.e5
    vge $v06, $v08, $v01
    vge $v26, $v04, $v24
    vge $v28, $v29, $v27
    vge $v02, $v23, $v25
    vadd $v05, $v06, $v06
    vadd $v07, $v26, $v26
    vadd $v03, $v28, $v28
    vadd $v08, $v02, $v02
    vadd $v01, $v09, $v31.e6
    vadd $v04, $v10, $v31.e6
    vadd $v24, $v11, $v31.e6
    vadd $v29, $v12, $v31.e6
    vge $v27, $v05, $v01
    vge $v23, $v07, $v04
    vge $v25, $v03, $v24
    vge $v06, $v08, $v29
    vmudl $v26, $v27, $v00.e4
    vmudl $v28, $v23, $v00.e5
    vmudl $v02, $v25, $v00.e6
    vmudl $v09, $v06, $v00.e7
    vmudn $v10, $v27, $v00.e4
    vmudn $v11, $v23, $v00.e5
    vmudn $v12, $v25, $v00.e6
    vmudn $v05, $v06, $v00.e7
    vmudn $v30, $v14, $v26
    vmadh $v30, $v13, $v26
    vmadn $v30, $v10, $v13
    vmadl $v30, $v14, $v10
    vmadn $v30, $v16, $v28
    vmadh $v30, $v15, $v28
    vmadn $v30, $v11, $v15
    vmadl $v30, $v16, $v11
    vmadn $v30, $v18, $v02
    lqv $v01, 0, 0, s3
    vmadh $v30, $v17, $v02
    vmadn $v30, $v12, $v17
    lqv $v07, 0, 16, s3
    vmadl $v30, $v18, $v12
    vmadn $v30, $v20, $v09
    vmadh $v30, $v19, $v09
    vmadn $v30, $v05, $v19
    vmadl $v30, $v20, $v05
    vsar $v04, COP2_ACC_HI
    vsar $v03, COP2_ACC_MD
    vaddc $v24, $v22, $v07
    vadd $v08, $v21, $v01
    nop
    nop
    vaddc $v29, $v24, $v03
    vadd $v27, $v08, $v04
    nop
    nop
    nop
    sqv $v27, 0, 0, s3
    sqv $v29, 0, 16, s3
    andi t0, s5, 7
    addiu s3, s3, 32
    beqz s5, words
    addiu t2, zero, 0xf80
    bnez t0, tile
    addiu s6, s6, -512
    addiu s6, s6, 512
    addiu s3, zero, 0xe80
    b tile
    addiu a0, a0, 16
words:
    addiu s4, zero, 0xe80
    lqv $v00, 0, 0, s4
    lqv $v01, 0, 16, s4
    lqv $v02, 0, 32, s4
    lqv $v03, 0, 48, s4
    lqv $v04, 0, 64, s4
    lqv $v05, 0, 80, s4
    lqv $v06, 0, 96, s4
    lqv $v07, 0, 112, s4
    lqv $v08, 0, 128, s4
    lqv $v09, 0, 144, s4
    lqv $v10, 0, 160, s4
    lqv $v11, 0, 176, s4
    lqv $v12, 0, 192, s4
    lqv $v13, 0, 208, s4
    lqv $v14, 0, 224, s4
    lqv $v15, 0, 240, s4
    ssv $v00, 0, 0, s4
    ssv $v01, 0, 2, s4
    ssv $v00, 2, 4, s4
    ssv $v01, 2, 6, s4
    ssv $v00, 4, 8, s4
    ssv $v01, 4, 10, s4
    ssv $v00, 6, 12, s4
    ssv $v01, 6, 14, s4
    ssv $v00, 8, 16, s4
    ssv $v01, 8, 18, s4
    ssv $v00, 10, 20, s4
    ssv $v01, 10, 22, s4
    ssv $v00, 12, 24, s4
    ssv $v01, 12, 26, s4
    ssv $v00, 14, 28, s4
    ssv $v01, 14, 30, s4
    ssv $v02, 0, 32, s4
    ssv $v03, 0, 34, s4
    ssv $v02, 2, 36, s4
    ssv $v03, 2, 38, s4
    ssv $v02, 4, 40, s4
    ssv $v03, 4, 42, s4
    ssv $v02, 6, 44, s4
    ssv $v03, 6, 46, s4
    ssv $v02, 8, 48, s4
    ssv $v03, 8, 50, s4
    ssv $v02, 10, 52, s4
    ssv $v03, 10, 54, s4
    ssv $v02, 12, 56, s4
    ssv $v03, 12, 58, s4
    ssv $v02, 14, 60, s4
    ssv $v03, 14, 62, s4
    ssv $v04, 0, 64, s4
    ssv $v05, 0, 66, s4
    ssv $v04, 2, 68, s4
    ssv $v05, 2, 70, s4
    ssv $v04, 4, 72, s4
    ssv $v05, 4, 74, s4
    ssv $v04, 6, 76, s4
    ssv $v05, 6, 78, s4
    ssv $v04, 8, 80, s4
    ssv $v05, 8, 82, s4
    ssv $v04, 10, 84, s4
    ssv $v05, 10, 86, s4
    ssv $v04, 12, 88, s4
    ssv $v05, 12, 90, s4
    ssv $v04, 14, 92, s4
    ssv $v05, 14, 94, s4
    ssv $v06, 0, 96, s4
    ssv $v07, 0, 98, s4
    ssv $v06, 2, 100, s4
    ssv $v07, 2, 102, s4
    ssv $v06, 4, 104, s4
    ssv $v07, 4, 106, s4
    ssv $v06, 6, 108, s4
    ssv $v07, 6, 110, s4
    ssv $v06, 8, 112, s4
    ssv $v07, 8, 114, s4
    ssv $v06, 10, 116, s4
    ssv $v07, 10, 118, s4
    ssv $v06, 12, 120, s4
    ssv $v07, 12, 122, s4
    ssv $v06, 14, 124, s4
    ssv $v07, 14, 126, s4
    addiu s4, s4, 128
    ssv $v08, 0, 0, s4
    ssv $v09, 0, 2, s4
    ssv $v08, 2, 4, s4
    ssv $v09, 2, 6, s4
    ssv $v08, 4, 8, s4
    ssv $v09, 4, 10, s4
    ssv $v08, 6, 12, s4
    ssv $v09, 6, 14, s4
    ssv $v08, 8, 16, s4
    ssv $v09, 8, 18, s4
    ssv $v08, 10, 20, s4
    ssv $v09, 10, 22, s4
    ssv $v08, 12, 24, s4
    ssv $v09, 12, 26, s4
    ssv $v08, 14, 28, s4
    ssv $v09, 14, 30, s4
    ssv $v10, 0, 32, s4
    ssv $v11, 0, 34, s4
    ssv $v10, 2, 36, s4
    ssv $v11, 2, 38, s4
    ssv $v10, 4, 40, s4
    ssv $v11, 4, 42, s4
    ssv $v10, 6, 44, s4
    ssv $v11, 6, 46, s4
    ssv $v10, 8, 48, s4
    ssv $v11, 8, 50, s4
    ssv $v10, 10, 52, s4
    ssv $v11, 10, 54, s4
    ssv $v10, 12, 56, s4
    ssv $v11, 12, 58, s4
    ssv $v10, 14, 60, s4
    ssv $v11, 14, 62, s4
    ssv $v12, 0, 64, s4
    ssv $v13, 0, 66, s4
    ssv $v12, 2, 68, s4
    ssv $v13, 2, 70, s4
    ssv $v12, 4, 72, s4
    ssv $v13, 4, 74, s4
    ssv $v12, 6, 76, s4
    ssv $v13, 6, 78, s4
    ssv $v12, 8, 80, s4
    ssv $v13, 8, 82, s4
    ssv $v12, 10, 84, s4
    ssv $v13, 10, 86, s4
    ssv $v12, 12, 88, s4
    ssv $v13, 12, 90, s4
    ssv $v12, 14, 92, s4
    ssv $v13, 14, 94, s4
    ssv $v14, 0, 96, s4
    ssv $v15, 0, 98, s4
    ssv $v14, 2, 100, s4
    ssv $v15, 2, 102, s4
    ssv $v14, 4, 104, s4
    ssv $v15, 4, 106, s4
    ssv $v14, 6, 108, s4
    ssv $v15, 6, 110, s4
    ssv $v14, 8, 112, s4
    ssv $v15, 8, 114, s4
    ssv $v14, 10, 116, s4
    ssv $v15, 10, 118, s4
    ssv $v14, 12, 120, s4
    ssv $v15, 12, 122, s4
    ssv $v14, 14, 124, s4
    ssv $v15, 14, 126, s4
    addiu s4, s4, -128
    mtc0 s4, COP0_DMA_SPADDR
    mtc0 s2, COP0_DMA_RAMADDR
    addiu t9, zero, 271
    mtc0 t9, COP0_DMA_WRITE
last:
    mfc0 t9, COP0_DMA_BUSY
    nop
    bnez t9, last
    nop
    sw s2, 0xfd0(zero)
    break
    nop
    .balign 8

.balign 8
/* Author · Codex GPT-6 · 01a2cd09-4ef9-7771-b952-2640331c5670 (both sums inlined, five loads in flight), on the program of t64-kernels · Claude Opus 5.6 */
