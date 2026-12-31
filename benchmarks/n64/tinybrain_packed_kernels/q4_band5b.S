/* V6 band5, with the conditional weight DMA from rsp-loops. */
#include <rsp.inc>
.set noreorder
.set noat
.text
.globl entry
.balign 8
entry:
    lw s0, 0xfc0(zero)
    lw s1, 0xfc4(zero)
    lw s2, 0xfc8(zero)
    lw s5, 0xfcc(zero)
    ori s7, zero, 0x000
    mtc0 s7, COP0_DMA_SPADDR
    mtc0 s1, COP0_DMA_RAMADDR
    ori t9, zero, 527
    mtc0 t9, COP0_DMA_READ
    ori s3, zero, 0x420
    mtc0 s3, COP0_DMA_SPADDR
    mtc0 s0, COP0_DMA_RAMADDR
    ori t9, zero, 1151
    mtc0 t9, COP0_DMA_READ
    ori t6, zero, 0xfa0
    lqv $v20, 0, 0, t6
    lqv $v30, 0, 16, t6
    vxor $v00, $v00, $v00
    ori s4, zero, 0xd20
    ori t8, zero, 0xe20
q4c_clear:
    sqv $v00, 0, 0, s4
    addiu s4, s4, 16
    bne s4, t8, q4c_clear
    nop
    sll s5, s5, 3
    addiu s5, s5, 1
    addiu s1, s1, 528
    addiu s0, s0, 1152
    ori s3, zero, 0x8a0
    ori a0, zero, 0xfae
    ori a3, zero, 0xf20
    ori t0, zero, 0x210
    ori t1, zero, 0xaa0
    ori t7, zero, 1151
    ori t9, zero, 0xe0
    ori s4, zero, 0xe00
    ori s6, zero, 0xf00
    vxor $v00, $v00, $v00
    vxor $v01, $v01, $v01
    vxor $v04, $v04, $v04
    vxor $v05, $v05, $v05
    vxor $v17, $v17, $v17
    vxor $v21, $v21, $v21
    vxor $v26, $v26, $v26
    vxor $v27, $v27, $v27
    addiu s5, s5, -1
    addiu t9, t9, 32
    xori t1, t1, 0xc80
    andi t3, s5, 7
    sltiu t3, t3, 1
    sll t4, t3, 1
    subu t3, zero, t3
.balign 8
q4c_tile:
    vsar $v29, COP2_ACC_MD
    mfc0 t6, COP0_DMA_BUSY
    vmudn $v31, $v00, $v26
    andi t3, t3, 0x210
    vmadn $v31, $v04, $v21
    xor t0, t0, t3
    vmadh $v31, $v01, $v26
    bnez t6, q4c_wait
    vmadh $v31, $v29, $v21
q4c_wait_back:
    vsar $v03, COP2_ACC_HI
    luv $v06, 0, -496, t1
    vsar $v07, COP2_ACC_MD
    luv $v01, 0, -512, t1
    luv $v10, 0, -488, t1
    luv $v12, 0, -480, t1
    vand $v04, $v06, $v20.e0
    lqv $v00, 0, 0, t0
    vmudn $v31, $v07, $v17.e0
    luv $v11, 0, -472, t1
    vmadh $v31, $v03, $v17.e0
    luv $v09, 0, -504, t1
    vsar $v08, COP2_ACC_HI
    luv $v13, 0, -464, t1
    vsar $v16, COP2_ACC_MD
    luv $v17, 0, -440, t1
    vmudh $v31, $v01, $v00.e0
    luv $v15, 0, -456, t1
    vand $v07, $v01, $v20.e0
    lqv $v03, 0, 16, t0
    vand $v01, $v09, $v20.e0
    lqv $v02, 0, 32, t0
    vaddc $v14, $v27, $v16
    luv $v22, 0, -432, t1
    vadd $v16, $v05, $v08
    luv $v19, 0, -448, t1
    vmadh $v31, $v07, $v03.e0
    vmadh $v31, $v09, $v00.e1
    vmadh $v31, $v01, $v03.e1
    sqv $v14, 0, 16, s4
    vmadh $v31, $v06, $v00.e2
    sqv $v16, 0, 0, s4
    vand $v08, $v10, $v20.e0
    ssv $v16, 0, 0, s6
    vmadh $v31, $v04, $v03.e2
    ssv $v16, 4, 8, s6
    vmadh $v31, $v10, $v00.e3
    ssv $v16, 8, 16, s6
    vand $v01, $v12, $v20.e0
    ssv $v16, 12, 24, s6
    vmadh $v31, $v08, $v03.e3
    ssv $v14, 0, 2, s6
    vmadh $v31, $v12, $v00.e4
    ssv $v16, 10, 20, s6
    vand $v05, $v11, $v20.e0
    ssv $v16, 6, 12, s6
    vmadh $v31, $v01, $v03.e4
    ssv $v16, 2, 4, s6
    vand $v01, $v13, $v20.e0
    ssv $v14, 2, 6, s6
    vmadh $v31, $v11, $v00.e5
    ssv $v16, 14, 28, s6
    vmadh $v31, $v05, $v03.e5
    ssv $v14, 4, 10, s6
    vmadh $v31, $v13, $v00.e6
    ssv $v14, 6, 14, s6
    vmadh $v31, $v01, $v03.e6
    ssv $v14, 8, 18, s6
    vmadh $v31, $v15, $v00.e7
    ssv $v14, 10, 22, s6
    vand $v00, $v15, $v20.e0
    ssv $v14, 12, 26, s6
    vand $v07, $v19, $v20.e0
    ssv $v14, 14, 30, s6
    vand $v05, $v17, $v20.e0
    lqv $v01, 0, 48, t0
    vand $v06, $v22, $v20.e0
    luv $v08, 0, -392, t1
    vmadh $v31, $v00, $v03.e7
    luv $v09, 0, -424, t1
    vmadh $v31, $v19, $v02.e0
    vmadh $v31, $v07, $v01.e0
    vmadh $v31, $v17, $v02.e1
    luv $v03, 0, -408, t1
    vmadh $v31, $v05, $v01.e1
    luv $v07, 0, -416, t1
    vmadh $v31, $v22, $v02.e2
    luv $v13, 0, -400, t1
    vand $v00, $v09, $v20.e0
    vmadh $v31, $v06, $v01.e2
    vmadh $v31, $v09, $v02.e3
    vand $v04, $v07, $v20.e0
    vmadh $v31, $v00, $v01.e3
    vmadh $v31, $v07, $v02.e4
    vand $v05, $v03, $v20.e0
    vmadh $v31, $v04, $v01.e4
    vmadh $v31, $v03, $v02.e5
    vand $v03, $v13, $v20.e0
    vand $v00, $v08, $v20.e0
    vmadh $v31, $v05, $v01.e5
    vmadh $v31, $v13, $v02.e6
    vmadh $v31, $v03, $v01.e6
    luv $v05, 0, -384, t1
    vmadh $v31, $v08, $v02.e7
    luv $v04, 0, -376, t1
    vmadh $v31, $v00, $v01.e7
    lqv $v02, 0, 64, t0
    vsar $v01, COP2_ACC_HI
    luv $v00, 0, -368, t1
    vsar $v03, COP2_ACC_MD
    lqv $v06, 0, 80, t0
    vand $v08, $v05, $v20.e0
    vmudh $v31, $v05, $v02.e0
    vand $v07, $v04, $v20.e0
    sqv $v01, 0, -512, t1
    vand $v10, $v00, $v20.e0
    sqv $v03, 0, -496, t1
    vmadh $v31, $v08, $v06.e0
    luv $v11, 0, -344, t1
    vmadh $v31, $v04, $v02.e1
    luv $v01, 0, -360, t1
    vmadh $v31, $v07, $v06.e1
    luv $v03, 0, -336, t1
    vmadh $v31, $v00, $v02.e2
    luv $v08, 0, -328, t1
    vmadh $v31, $v10, $v06.e2
    luv $v00, 0, -352, t1
    vand $v04, $v01, $v20.e0
    luv $v07, 0, -320, t1
    vmadh $v31, $v01, $v02.e3
    luv $v09, 0, -312, t1
    vand $v01, $v03, $v20.e0
    lqv $v10, 0, 96, t0
    vand $v14, $v00, $v20.e0
    lqv $v13, 0, 112, t0
    vmadh $v31, $v04, $v06.e3
    luv $v16, 0, -304, t1
    vand $v04, $v11, $v20.e0
    luv $v05, 0, -296, t1
    vmadh $v31, $v00, $v02.e4
    luv $v17, 0, -288, t1
    vmadh $v31, $v14, $v06.e4
    luv $v00, 0, -280, t1
    vmadh $v31, $v11, $v02.e5
    luv $v12, 0, -272, t1
    vmadh $v31, $v04, $v06.e5
    luv $v11, 0, -264, t1
    vmadh $v31, $v03, $v02.e6
    vmadh $v31, $v01, $v06.e6
    vand $v04, $v08, $v20.e0
    vmadh $v31, $v08, $v02.e7
    vand $v01, $v07, $v20.e0
    vand $v03, $v09, $v20.e0
    vmadh $v31, $v04, $v06.e7
    vmadh $v31, $v07, $v10.e0
    vmadh $v31, $v01, $v13.e0
    vand $v01, $v16, $v20.e0
    mtc0 s3, COP0_DMA_SPADDR
    vmadh $v31, $v09, $v10.e1
    xori s3, s3, 0xc80
    vmadh $v31, $v03, $v13.e1
    slti a1, s5, 2
    vmadh $v31, $v16, $v10.e2
    mtc0 s0, COP0_DMA_RAMADDR
    vmadh $v31, $v01, $v13.e2
    andi t8, s5, 7
    vand $v01, $v05, $v20.e0
    addiu t2, t1, 1024
    vand $v27, $v17, $v20.e0
    addu a0, a0, t4
    vmadh $v31, $v05, $v10.e3
    andi t9, t9, 0xff
    vand $v05, $v00, $v20.e0
    addiu s6, t9, 3616
    vmadh $v31, $v01, $v13.e3
    addiu s4, t9, 3360
    vmadh $v31, $v17, $v10.e4
    addiu t8, t8, -7
    vmadh $v31, $v27, $v13.e4
    vmadh $v31, $v00, $v10.e5
    vand $v00, $v12, $v20.e0
    vand $v02, $v11, $v20.e0
    bnez a1, no_weight
    vmadh $v31, $v05, $v13.e5
    mtc0 t7, COP0_DMA_READ
no_weight:
    vmadh $v31, $v12, $v10.e6
    vmadh $v31, $v00, $v13.e6
    addiu s0, s0, 1152
    luv $v01, 0, -256, t1
    vmadh $v31, $v11, $v10.e7
    luv $v05, 0, -248, t1
    vmadh $v31, $v02, $v13.e7
    lqv $v03, 0, 128, t0
    vsar $v06, COP2_ACC_HI
    luv $v07, 0, -240, t1
    vsar $v02, COP2_ACC_MD
    lqv $v00, 0, 144, t0
    vand $v04, $v01, $v20.e0
    beqz t8, q4c_act
    vmudh $v31, $v01, $v03.e0
q4c_act_back:
    vand $v01, $v05, $v20.e0
    sqv $v06, 0, -384, t1
    vand $v11, $v07, $v20.e0
    sqv $v02, 0, -368, t1
    vmadh $v31, $v04, $v00.e0
    luv $v02, 0, -216, t1
    vmadh $v31, $v05, $v03.e1
    luv $v08, 0, -232, t1
    vmadh $v31, $v01, $v00.e1
    luv $v09, 0, -208, t1
    vmadh $v31, $v07, $v03.e2
    luv $v01, 0, -200, t1
    vmadh $v31, $v11, $v00.e2
    luv $v05, 0, -224, t1
    vand $v07, $v08, $v20.e0
    luv $v04, 0, -192, t1
    vmadh $v31, $v08, $v03.e3
    luv $v11, 0, -184, t1
    vand $v06, $v09, $v20.e0
    lqv $v08, 0, 160, t0
    vand $v10, $v05, $v20.e0
    lqv $v13, 0, 176, t0
    vmadh $v31, $v07, $v00.e3
    luv $v12, 0, -176, t1
    vand $v14, $v02, $v20.e0
    luv $v15, 0, -168, t1
    vmadh $v31, $v05, $v03.e4
    luv $v07, 0, -160, t1
    vmadh $v31, $v10, $v00.e4
    luv $v16, 0, -152, t1
    vmadh $v31, $v02, $v03.e5
    luv $v10, 0, -144, t1
    vmadh $v31, $v14, $v00.e5
    luv $v17, 0, -136, t1
    vmadh $v31, $v09, $v03.e6
    vmadh $v31, $v06, $v00.e6
    vand $v02, $v01, $v20.e0
    vmadh $v31, $v01, $v03.e7
    vand $v01, $v04, $v20.e0
    vand $v06, $v11, $v20.e0
    vmadh $v31, $v02, $v00.e7
    vmadh $v31, $v04, $v08.e0
    vmadh $v31, $v01, $v13.e0
    vand $v00, $v12, $v20.e0
    vmadh $v31, $v11, $v08.e1
    vmadh $v31, $v06, $v13.e1
    vmadh $v31, $v12, $v08.e2
    vmadh $v31, $v00, $v13.e2
    vand $v01, $v15, $v20.e0
    vand $v02, $v07, $v20.e0
    vmadh $v31, $v15, $v08.e3
    vand $v05, $v16, $v20.e0
    vmadh $v31, $v01, $v13.e3
    vmadh $v31, $v07, $v08.e4
    vmadh $v31, $v02, $v13.e4
    vmadh $v31, $v16, $v08.e5
    vand $v02, $v10, $v20.e0
    vand $v01, $v17, $v20.e0
    vmadh $v31, $v05, $v13.e5
    vmadh $v31, $v10, $v08.e6
    vmadh $v31, $v02, $v13.e6
    luv $v00, 0, -128, t1
    vmadh $v31, $v17, $v08.e7
    luv $v02, 0, -120, t1
    vmadh $v31, $v01, $v13.e7
    lqv $v04, 0, 192, t0
    vsar $v06, COP2_ACC_HI
    luv $v03, 0, -112, t1
    vsar $v01, COP2_ACC_MD
    lqv $v08, 0, 208, t0
    vand $v07, $v00, $v20.e0
    vmudh $v31, $v00, $v04.e0
    vand $v00, $v02, $v20.e0
    sqv $v06, 0, -256, t1
    vand $v05, $v03, $v20.e0
    sqv $v01, 0, -240, t1
    vmadh $v31, $v07, $v08.e0
    luv $v01, 0, -88, t1
    vmadh $v31, $v02, $v04.e1
    luv $v06, 0, -104, t1
    vmadh $v31, $v00, $v08.e1
    luv $v02, 0, -80, t1
    vmadh $v31, $v03, $v04.e2
    luv $v00, 0, -72, t1
    vmadh $v31, $v05, $v08.e2
    luv $v03, 0, -96, t1
    vand $v07, $v06, $v20.e0
    luv $v05, 0, -64, t1
    vmadh $v31, $v06, $v04.e3
    luv $v10, 0, -56, t1
    vand $v06, $v02, $v20.e0
    lqv $v09, 0, 224, t0
    vand $v12, $v03, $v20.e0
    lqv $v11, 0, 240, t0
    vmadh $v31, $v07, $v08.e3
    luv $v13, 0, -48, t1
    vand $v07, $v01, $v20.e0
    luv $v16, 0, -40, t1
    vmadh $v31, $v03, $v04.e4
    luv $v14, 0, -32, t1
    vmadh $v31, $v12, $v08.e4
    luv $v17, 0, -24, t1
    vmadh $v31, $v01, $v04.e5
    luv $v12, 0, -16, t1
    vmadh $v31, $v07, $v08.e5
    luv $v01, 0, -8, t1
    vmadh $v31, $v02, $v04.e6
    vmadh $v31, $v06, $v08.e6
    vand $v02, $v00, $v20.e0
    vmadh $v31, $v00, $v04.e7
    vand $v00, $v05, $v20.e0
    vand $v04, $v10, $v20.e0
    vmadh $v31, $v02, $v08.e7
    vmadh $v31, $v05, $v09.e0
    vmadh $v31, $v00, $v11.e0
    vand $v03, $v13, $v20.e0
    vmadh $v31, $v10, $v09.e1
    vmadh $v31, $v04, $v11.e1
    vmadh $v31, $v13, $v09.e2
    vmadh $v31, $v03, $v11.e2
    vand $v02, $v16, $v20.e0
    vand $v06, $v14, $v20.e0
    vmadh $v31, $v16, $v09.e3
    vand $v03, $v17, $v20.e0
    vmadh $v31, $v02, $v11.e3
    vmadh $v31, $v14, $v09.e4
    vmadh $v31, $v06, $v11.e4
    vmadh $v31, $v17, $v09.e5
    vand $v02, $v12, $v20.e0
    vand $v00, $v01, $v20.e0
    vmadh $v31, $v03, $v11.e5
    vmadh $v31, $v12, $v09.e6
    vmadh $v31, $v02, $v11.e6
    luv $v03, 0, 0, t1
    vmadh $v31, $v01, $v09.e7
    luv $v04, 0, 8, t1
    vmadh $v31, $v00, $v11.e7
    lqv $v06, 0, 256, t0
    vsar $v02, COP2_ACC_HI
    luv $v05, 0, 16, t1
    vsar $v00, COP2_ACC_MD
    lqv $v01, 0, 272, t0
    vand $v10, $v03, $v20.e0
    vmudh $v31, $v03, $v06.e0
    vand $v03, $v04, $v20.e0
    sqv $v02, 0, -128, t1
    vand $v02, $v05, $v20.e0
    sqv $v00, 0, -112, t1
    vmadh $v31, $v10, $v01.e0
    luv $v07, 0, 40, t1
    vmadh $v31, $v04, $v06.e1
    luv $v08, 0, 24, t1
    vmadh $v31, $v03, $v01.e1
    luv $v09, 0, 48, t1
    vmadh $v31, $v05, $v06.e2
    luv $v00, 0, 56, t1
    vmadh $v31, $v02, $v01.e2
    luv $v03, 0, 32, t1
    vand $v02, $v08, $v20.e0
    luv $v04, 0, 64, t1
    vmadh $v31, $v08, $v06.e3
    luv $v05, 0, 72, t1
    vand $v08, $v09, $v20.e0
    lqv $v11, 0, 288, t0
    vand $v12, $v03, $v20.e0
    lqv $v16, 0, 304, t0
    vmadh $v31, $v02, $v01.e3
    luv $v13, 0, 80, t1
    vand $v02, $v07, $v20.e0
    luv $v17, 0, 88, t1
    vmadh $v31, $v03, $v06.e4
    luv $v15, 0, 96, t1
    vmadh $v31, $v12, $v01.e4
    luv $v14, 0, 104, t1
    vmadh $v31, $v07, $v06.e5
    luv $v03, 0, 112, t1
    vmadh $v31, $v02, $v01.e5
    luv $v07, 0, 120, t1
    vmadh $v31, $v09, $v06.e6
    vmadh $v31, $v08, $v01.e6
    vand $v02, $v00, $v20.e0
    vmadh $v31, $v00, $v06.e7
    vand $v00, $v04, $v20.e0
    vand $v06, $v05, $v20.e0
    vmadh $v31, $v02, $v01.e7
    vmadh $v31, $v04, $v11.e0
    vmadh $v31, $v00, $v16.e0
    vand $v00, $v13, $v20.e0
    vmadh $v31, $v05, $v11.e1
    lqv $v01, 0, 336, t0
    vmadh $v31, $v06, $v16.e1
    vmadh $v31, $v13, $v11.e2
    luv $v04, 0, 168, t1
    vmadh $v31, $v00, $v16.e2
    vand $v00, $v17, $v20.e0
    vand $v02, $v15, $v20.e0
    vmadh $v31, $v17, $v11.e3
    vand $v06, $v14, $v20.e0
    vmadh $v31, $v00, $v16.e3
    vmadh $v31, $v15, $v11.e4
    vmadh $v31, $v02, $v16.e4
    vmadh $v31, $v14, $v11.e5
    vand $v05, $v03, $v20.e0
    vand $v08, $v07, $v20.e0
    vmadh $v31, $v06, $v16.e5
    vmadh $v31, $v03, $v11.e6
    vmadh $v31, $v05, $v16.e6
    luv $v00, 0, 136, t1
    vmadh $v31, $v07, $v11.e7
    luv $v02, 0, 128, t1
    vmadh $v31, $v08, $v16.e7
    lqv $v07, 0, 240, t1
    vsar $v09, COP2_ACC_HI
    lqv $v08, 0, 320, t0
    vsar $v03, COP2_ACC_MD
    lqv $v10, 0, 208, t1
    vand $v05, $v02, $v20.e0
    vand $v14, $v07, $v30.e7
    vand $v11, $v00, $v20.e0
    sqv $v09, 0, 0, t1
    vand $v06, $v10, $v30.e7
    sqv $v03, 0, 16, t1
    vmudh $v31, $v02, $v08.e0
    vmadh $v31, $v05, $v01.e0
    luv $v02, 0, 152, t1
    vmadh $v31, $v00, $v08.e1
    lqv $v03, 0, 176, t1
    vmadh $v31, $v11, $v01.e1
    luv $v00, 0, 144, t1
    vand $v05, $v04, $v20.e0
    lqv $v07, 0, 368, t0
    vand $v17, $v02, $v20.e0
    luv $v09, 0, 160, t1
    vand $v10, $v03, $v30.e7
    lqv $v11, 0, 224, t1
    vand $v13, $v00, $v20.e0
    luv $v03, 0, 176, t1
    vmadh $v31, $v00, $v08.e2
    luv $v18, 0, 184, t1
    vand $v12, $v09, $v20.e0
    lqv $v00, 0, 192, t1
    vand $v19, $v11, $v30.e7
    luv $v22, 0, 200, t1
    vmadh $v31, $v13, $v01.e2
    vmadh $v31, $v02, $v08.e3
    lqv $v11, 0, 352, t0
    vand $v13, $v00, $v30.e7
    sqv $v10, 0, 128, t1
    vmadh $v31, $v17, $v01.e3
    luv $v02, 0, 128, t1
    vmadh $v31, $v09, $v08.e4
    sqv $v06, 0, 160, t1
    vmadh $v31, $v12, $v01.e4
    luv $v00, 0, 136, t1
    vmadh $v31, $v04, $v08.e5
    sqv $v13, 0, 144, t1
    vmadh $v31, $v05, $v01.e5
    luv $v04, 0, 192, t1
    vmadh $v31, $v03, $v08.e6
    sqv $v19, 0, 176, t1
    vmadh $v31, $v02, $v01.e6
    luv $v03, 0, 144, t1
    vmadh $v31, $v18, $v08.e7
    sqv $v14, 0, 192, t1
    vmadh $v31, $v00, $v01.e7
    luv $v02, 0, 152, t1
    vmadh $v31, $v04, $v11.e0
    luv $v06, 0, 208, t1
    vmadh $v31, $v03, $v07.e0
    luv $v01, 0, 160, t1
    vmadh $v31, $v22, $v11.e1
    luv $v05, 0, 216, t1
    vmadh $v31, $v02, $v07.e1
    luv $v00, 0, 168, t1
    vmadh $v31, $v06, $v11.e2
    luv $v02, 0, 224, t1
    vmadh $v31, $v01, $v07.e2
    luv $v04, 0, 176, t1
    vmadh $v31, $v05, $v11.e3
    luv $v01, 0, 232, t1
    vmadh $v31, $v00, $v07.e3
    luv $v03, 0, 184, t1
    vmadh $v31, $v02, $v11.e4
    luv $v08, 0, 240, t1
    vmadh $v31, $v04, $v07.e4
    luv $v00, 0, 192, t1
    vmadh $v31, $v01, $v11.e5
    luv $v02, 0, 248, t1
    vmadh $v31, $v03, $v07.e5
    luv $v01, 0, 200, t1
    vmadh $v31, $v08, $v11.e6
    vmadh $v31, $v00, $v07.e6
    luv $v03, 0, 264, t1
    vmadh $v31, $v02, $v11.e7
    luv $v00, 0, 256, t1
    vmadh $v31, $v01, $v07.e7
    lqv $v02, 0, 368, t1
    vsar $v04, COP2_ACC_HI
    lqv $v10, 0, 384, t0
    vsar $v01, COP2_ACC_MD
    lqv $v13, 0, 336, t1
    vand $v07, $v00, $v20.e0
    vand $v06, $v02, $v30.e7
    lqv $v08, 0, 400, t0
    vand $v02, $v03, $v20.e0
    sqv $v04, 0, 128, t1
    vand $v05, $v13, $v30.e7
    luv $v04, 0, 296, t1
    vmudh $v31, $v00, $v10.e0
    sqv $v01, 0, 144, t1
    vmadh $v31, $v07, $v08.e0
    luv $v01, 0, 280, t1
    vmadh $v31, $v03, $v10.e1
    lqv $v07, 0, 304, t1
    vmadh $v31, $v02, $v08.e1
    luv $v09, 0, 272, t1
    vand $v02, $v04, $v20.e0
    lqv $v00, 0, 432, t0
    vand $v12, $v01, $v20.e0
    luv $v21, 0, 288, t1
    vand $v14, $v07, $v30.e7
    lqv $v11, 0, 352, t1
    vand $v13, $v09, $v20.e0
    luv $v07, 0, 304, t1
    vmadh $v31, $v09, $v10.e2
    luv $v15, 0, 312, t1
    vand $v18, $v21, $v20.e0
    lqv $v03, 0, 320, t1
    vand $v16, $v11, $v30.e7
    luv $v09, 0, 328, t1
    vmadh $v31, $v13, $v08.e2
    vmadh $v31, $v01, $v10.e3
    lqv $v11, 0, 416, t0
    vand $v01, $v03, $v30.e7
    sqv $v14, 0, 256, t1
    vmadh $v31, $v12, $v08.e3
    luv $v13, 0, 256, t1
    vmadh $v31, $v21, $v10.e4
    sqv $v05, 0, 288, t1
    vmadh $v31, $v18, $v08.e4
    luv $v03, 0, 264, t1
    vmadh $v31, $v04, $v10.e5
    sqv $v01, 0, 272, t1
    vmadh $v31, $v02, $v08.e5
    luv $v04, 0, 320, t1
    vmadh $v31, $v07, $v10.e6
    sqv $v16, 0, 304, t1
    vmadh $v31, $v13, $v08.e6
    luv $v07, 0, 272, t1
    vmadh $v31, $v15, $v10.e7
    sqv $v06, 0, 320, t1
    vmadh $v31, $v03, $v08.e7
    luv $v01, 0, 280, t1
    vmadh $v31, $v04, $v11.e0
    luv $v03, 0, 336, t1
    vmadh $v31, $v07, $v00.e0
    luv $v02, 0, 288, t1
    vmadh $v31, $v09, $v11.e1
    luv $v04, 0, 344, t1
    vmadh $v31, $v01, $v00.e1
    luv $v09, 0, 296, t1
    vmadh $v31, $v03, $v11.e2
    luv $v05, 0, 352, t1
    vmadh $v31, $v02, $v00.e2
    luv $v01, 0, 304, t1
    vmadh $v31, $v04, $v11.e3
    luv $v02, 0, 360, t1
    vmadh $v31, $v09, $v00.e3
    luv $v03, 0, 312, t1
    vmadh $v31, $v05, $v11.e4
    luv $v07, 0, 368, t1
    vmadh $v31, $v01, $v00.e4
    luv $v05, 0, 320, t1
    vmadh $v31, $v02, $v11.e5
    luv $v04, 0, 376, t1
    vmadh $v31, $v03, $v00.e5
    luv $v01, 0, 328, t1
    vmadh $v31, $v07, $v11.e6
    lpv $v03, 0, -440, t2
    vmadh $v31, $v05, $v00.e6
    lpv $v07, 0, -400, t2
    vmadh $v31, $v04, $v11.e7
    lpv $v05, 0, -448, t2
    vmadh $v31, $v01, $v00.e7
    lpv $v02, 0, -424, t2
    vsar $v08, COP2_ACC_HI
    lpv $v04, 0, -416, t2
    vsar $v06, COP2_ACC_MD
    lpv $v00, 0, -408, t2
    vmudn $v31, $v05, $v30.e6
    vmadl $v31, $v07, $v30.e4
    lpv $v01, 0, -432, t2
    vmadl $v31, $v02, $v20.e5
    sqv $v08, 0, 256, t1
    vmadl $v31, $v00, $v20.e7
    lpv $v08, 0, -392, t2
    vmadl $v31, $v04, $v20.e6
    sqv $v06, 0, 272, t1
    vmadl $v31, $v01, $v20.e4
    luv $v10, 0, 384, t1
    vmadl $v31, $v03, $v20.e3
    luv $v09, 0, 392, t1
    vmadl $v21, $v08, $v30.e5
    luv $v06, 0, 400, t1
    vand $v15, $v03, $v20.e2
    luv $v12, 0, 416, t1
    vand $v14, $v04, $v20.e2
    lqv $v11, 0, 448, t0
    vand $v04, $v00, $v20.e2
    luv $v03, 0, 424, t1
    vand $v00, $v07, $v20.e2
    lqv $v16, 0, 464, t1
    vand $v17, $v01, $v20.e2
    lqv $v13, 0, 496, t1
    vand $v01, $v10, $v20.e0
    lqv $v19, 0, 464, t0
    vmudh $v31, $v10, $v11.e0
    lqv $v22, 0, 432, t1
    vand $v07, $v02, $v20.e2
    luv $v10, 0, 408, t1
    vand $v18, $v08, $v20.e2
    lpv $v02, 0, -512, t2
    vand $v23, $v13, $v30.e7
    luv $v08, 0, 432, t1
    vmadh $v31, $v01, $v19.e0
    lqv $v13, 0, 480, t1
    vand $v25, $v09, $v20.e0
    lqv $v26, 0, 496, t0
    vmadh $v31, $v09, $v11.e1
    luv $v24, 0, 448, t1
    vand $v01, $v16, $v30.e7
    lqv $v09, 0, 448, t1
    vand $v16, $v05, $v20.e2
    vmadh $v31, $v25, $v19.e1
    luv $v27, 0, 456, t1
    vand $v05, $v06, $v20.e0
    sqv $v23, 0, 448, t1
    vmadh $v31, $v06, $v11.e2
    luv $v23, 0, 440, t1
    vand $v29, $v03, $v20.e0
    sqv $v01, 0, 416, t1
    vand $v25, $v10, $v20.e0
    luv $v01, 0, 464, t1
    vand $v28, $v22, $v30.e7
    vmadh $v31, $v05, $v19.e2
    luv $v22, 0, 472, t1
    vmadh $v31, $v10, $v11.e3
    vand $v05, $v12, $v20.e0
    vand $v10, $v13, $v30.e7
    sqv $v28, 0, 384, t1
    vmadh $v31, $v25, $v19.e3
    luv $v06, 0, 416, t1
    vmadh $v31, $v12, $v11.e4
    lqv $v13, 0, 480, t0
    vand $v28, $v09, $v30.e7
    luv $v25, 0, 392, t1
    vmadh $v31, $v05, $v19.e4
    luv $v09, 0, 384, t1
    vmadh $v31, $v03, $v11.e5
    vmadh $v31, $v29, $v19.e5
    luv $v03, 0, 496, t1
    vmadh $v31, $v08, $v11.e6
    sqv $v28, 0, 400, t1
    vmadh $v31, $v09, $v19.e6
    luv $v29, 0, 400, t1
    vmadh $v31, $v23, $v11.e7
    sqv $v10, 0, 432, t1
    vmadh $v31, $v25, $v19.e7
    luv $v09, 0, 408, t1
    vmadh $v31, $v24, $v13.e0
    luv $v10, 0, 480, t1
    vmadh $v31, $v29, $v26.e0
    luv $v05, 0, 432, t1
    vmadh $v31, $v27, $v13.e1
    luv $v08, 0, 504, t1
    vmadh $v31, $v09, $v26.e1
    luv $v12, 0, 424, t1
    vmadh $v31, $v01, $v13.e2
    lqv $v23, 0, 512, t0
    vmadh $v31, $v06, $v26.e2
    lpv $v19, 0, -472, t2
    vmadh $v31, $v22, $v13.e3
    luv $v06, 0, 488, t1
    vmadh $v31, $v12, $v26.e3
    luv $v11, 0, 440, t1
    vmadh $v31, $v10, $v13.e4
    lpv $v25, 0, -504, t2
    vmadh $v31, $v05, $v26.e4
    luv $v09, 0, 448, t1
    vmadh $v31, $v06, $v13.e5
    lpv $v01, 0, -464, t2
    vmadh $v31, $v11, $v26.e5
    luv $v10, 0, 456, t1
    vmadh $v31, $v03, $v13.e6
    lqv $v05, 0, -496, t1
    vmadh $v31, $v09, $v26.e6
    lpv $v06, 0, -488, t2
    vmadh $v31, $v08, $v13.e7
    lqv $v03, 0, 256, t1
    vmadh $v31, $v10, $v26.e7
    lqv $v11, 0, -256, t1
    vsar $v09, COP2_ACC_HI
    lpv $v10, 0, -456, t2
    vsar $v12, COP2_ACC_MD
    lpv $v08, 0, -480, t2
    vmudh $v31, $v16, $v23.e0
    lqv $v28, 0, -240, t1
    vmadh $v31, $v15, $v23.e1
    lqv $v13, 0, 128, t1
    vmadh $v31, $v17, $v23.e2
    lqv $v22, 0, -368, t1
    vmadh $v31, $v07, $v23.e3
    lpv $v15, 0, -496, t2
    vmadh $v31, $v14, $v23.e4
    lqv $v07, 0, -112, t1
    vmadh $v31, $v04, $v23.e5
    lqv $v14, 0, 0, t1
    vmadh $v31, $v00, $v23.e6
    lqv $v04, 0, -512, t1
    vmadh $v31, $v18, $v23.e7
    lqv $v00, 0, -128, t1
    vsar $v18, COP2_ACC_MD
    lqv $v16, 0, 272, t1
    vsar $v24, COP2_ACC_HI
    lsv $v17, 0, 0, a0
    vand $v23, $v02, $v20.e2
    lqv $v27, 0, 16, s4
    vmudn $v31, $v02, $v30.e6
    addiu s5, s5, -1
    vmadl $v31, $v08, $v20.e6
    vmadl $v31, $v06, $v20.e5
    vmadl $v31, $v25, $v20.e3
    vmadl $v31, $v01, $v30.e4
    vmadl $v31, $v19, $v20.e7
    addiu t9, t9, 32
    vmadl $v31, $v15, $v20.e4
    vmadl $v26, $v10, $v30.e5
    vand $v02, $v19, $v20.e2
    vand $v29, $v25, $v20.e2
    vand $v25, $v01, $v20.e2
    vand $v19, $v06, $v20.e2
    vand $v01, $v10, $v20.e2
    vand $v06, $v15, $v20.e2
    vand $v15, $v08, $v20.e2
    vmudn $v31, $v05, $v23
    lqv $v10, 0, 16, t1
    vmadh $v31, $v03, $v25
    lqv $v08, 0, -384, t1
    vmadh $v31, $v11, $v06
    lqv $v05, 0, 0, s4
    vmadh $v31, $v09, $v01
    lqv $v11, 0, 144, t1
    vmadn $v31, $v28, $v06
    vmadh $v31, $v13, $v02
    vmadn $v31, $v12, $v01
    vmadn $v31, $v22, $v29
    vmadn $v31, $v07, $v19
    vmadh $v31, $v14, $v15
    vmadh $v31, $v04, $v23
    vmadh $v31, $v00, $v19
    vmadn $v31, $v16, $v25
    sqv $v26, 0, 0, a3
    vmadn $v31, $v10, $v15
    xori t1, t1, 0xc80
    vmadh $v31, $v08, $v29
    vmadn $v31, $v11, $v02
    andi t3, s5, 7
    vsar $v01, COP2_ACC_HI
    sltiu t3, t3, 1
    vsar $v00, COP2_ACC_MD
    sll t4, t3, 1
    vmudl $v31, $v18, $v20.e1
    subu t3, zero, t3
    vmadm $v31, $v24, $v20.e1
    bgtz s5, q4c_tile
    vsar $v04, COP2_ACC_LO
    vsar $v29, COP2_ACC_MD
    vmudn $v31, $v00, $v26
    vmadn $v31, $v04, $v21
    vmadh $v31, $v01, $v26
    vmadh $v31, $v29, $v21
    vsar $v03, COP2_ACC_HI
    vsar $v07, COP2_ACC_MD
    vmudn $v31, $v07, $v17.e0
    vmadh $v31, $v03, $v17.e0
    vsar $v08, COP2_ACC_HI
    vsar $v16, COP2_ACC_MD
    vaddc $v14, $v27, $v16
    vadd $v16, $v05, $v08
    sqv $v14, 0, 16, s4
    sqv $v16, 0, 0, s4
    ssv $v16, 0, 0, s6
    ssv $v16, 4, 8, s6
    ssv $v16, 8, 16, s6
    ssv $v16, 12, 24, s6
    ssv $v14, 0, 2, s6
    ssv $v16, 10, 20, s6
    ssv $v16, 6, 12, s6
    ssv $v16, 2, 4, s6
    ssv $v14, 2, 6, s6
    ssv $v16, 14, 28, s6
    ssv $v14, 4, 10, s6
    ssv $v14, 6, 14, s6
    ssv $v14, 8, 18, s6
    ssv $v14, 10, 22, s6
    ssv $v14, 12, 26, s6
    ssv $v14, 14, 30, s6
    ori t8, zero, 0xe20
    mtc0 t8, COP0_DMA_SPADDR
    mtc0 s2, COP0_DMA_RAMADDR
    ori t9, zero, 271
    mtc0 t9, COP0_DMA_WRITE
q4c_out:
    mfc0 t6, COP0_DMA_BUSY
    nop
    bnez t6, q4c_out
    nop
    sw s2, 0xfd0(zero)
    break
    nop
q4c_wait:
    mfc0 t6, COP0_DMA_BUSY
    nop
    bnez t6, q4c_wait
    nop
    j q4c_wait_back
    nop
q4c_act:
    addiu t8, s5, -7
    blez t8, q4c_act_back
    xori s7, s7, 0x210
    mtc0 s7, COP0_DMA_SPADDR
    mtc0 s1, COP0_DMA_RAMADDR
    ori t8, zero, 527
    mtc0 t8, COP0_DMA_READ
    j q4c_act_back
    addiu s1, s1, 528
.balign 8
/* Author — Codex GPT-6 · 01a2cd0c-fa26-7232-9af5-dc53c40c7162 */
