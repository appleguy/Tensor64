# Eight Q6 tiles of a down matrix: the RSP fetches the activations itself (command word 3 is their address).
#include <rsp.inc>
.set noreorder
.set noat
.text
.balign 8
.globl _start
_start:
    lw s0, 0xfc0(zero)
    lw s1, 0xfc4(zero)
    lw a0, 0xfcc(zero)
    ori t9, zero, 287
    mtc0 zero, COP0_DMA_SPADDR
    mtc0 a0, COP0_DMA_RAMADDR
    mtc0 t9, COP0_DMA_READ
    ori s2, zero, 0x240
    ori a3, zero, 1663
    mtc0 s2, COP0_DMA_SPADDR
    mtc0 s0, COP0_DMA_RAMADDR
    mtc0 a3, COP0_DMA_READ
    ori t0, zero, 256
    mtc2 t0, $v30.e0
    ori s3, zero, 0x120
    ori s4, zero, 8
    lui s5, 0x400
    ori s5, s5, 0x301f
act_ready:
    mfc0 t9, COP0_DMA_FULL
    nop
    bnez t9, act_ready
    nop
    lqv $v00, 0, 0, zero
    lqv $v01, 0, 16, zero
    lqv $v02, 0, 32, zero
    lqv $v03, 0, 48, zero
    lqv $v04, 0, 64, zero
    lqv $v05, 0, 80, zero
    vmudn $v16, $v00, $v30.e0
    lqv $v06, 0, 96, zero
    vmudn $v17, $v01, $v30.e0
    lqv $v07, 0, 112, zero
    vmudn $v18, $v02, $v30.e0
    lqv $v08, 0, 128, zero
    vmudn $v19, $v03, $v30.e0
    lqv $v09, 0, 144, zero
    vmudn $v20, $v04, $v30.e0
    lqv $v10, 0, 160, zero
    vmudn $v21, $v05, $v30.e0
    lqv $v11, 0, 176, zero
    vmudn $v22, $v06, $v30.e0
    lqv $v12, 0, 192, zero
    vmudn $v23, $v07, $v30.e0
    lqv $v13, 0, 208, zero
    vmudn $v24, $v08, $v30.e0
    lqv $v14, 0, 224, zero
    vmudn $v25, $v09, $v30.e0
    lqv $v15, 0, 240, zero
    vmudn $v26, $v10, $v30.e0
    vmudn $v27, $v11, $v30.e0
    spv $v00, 0, 0, zero
    spv $v16, 0, 8, zero
    vmudn $v28, $v12, $v30.e0
    spv $v01, 0, 16, zero
    spv $v17, 0, 24, zero
    vmudn $v29, $v13, $v30.e0
    spv $v02, 0, 32, zero
    spv $v18, 0, 40, zero
    vmudn $v00, $v14, $v30.e0
    spv $v03, 0, 48, zero
    spv $v19, 0, 56, zero
    vmudn $v01, $v15, $v30.e0
    spv $v04, 0, 64, zero
    spv $v20, 0, 72, zero
    spv $v05, 0, 80, zero
    spv $v21, 0, 88, zero
    spv $v06, 0, 96, zero
    spv $v22, 0, 104, zero
    spv $v07, 0, 112, zero
    spv $v23, 0, 120, zero
    spv $v08, 0, 128, zero
    spv $v24, 0, 136, zero
    spv $v09, 0, 144, zero
    spv $v25, 0, 152, zero
    spv $v10, 0, 160, zero
    spv $v26, 0, 168, zero
    spv $v11, 0, 176, zero
    spv $v27, 0, 184, zero
    spv $v12, 0, 192, zero
    spv $v28, 0, 200, zero
    spv $v13, 0, 208, zero
    spv $v29, 0, 216, zero
    spv $v14, 0, 224, zero
    spv $v00, 0, 232, zero
    spv $v15, 0, 240, zero
    spv $v01, 0, 248, zero
    vxor $v31, $v31, $v31
    ori t0, zero, 128
    mtc2 t0, $v12.e0
    ori t1, zero, 1920
    mtc2 t1, $v10.e0
    ori t0, zero, 2048
    mtc2 t0, $v12.e1
    ori t1, zero, 6144
    mtc2 t1, $v10.e1
    ori t0, zero, 65408
    mtc2 t0, $v12.e2
    ori t1, zero, 1536
    mtc2 t1, $v10.e2
    ori t0, zero, 512
    mtc2 t0, $v12.e3
    ori t1, zero, 768
    mtc2 t1, $v10.e3
    ori t0, zero, 65024
    mtc2 t0, $v12.e4
    ori t0, zero, 8192
    mtc2 t0, $v12.e5
    ori t0, zero, 16384
    mtc2 t0, $v12.e6
    ori t0, zero, 65280
    mtc2 t0, $v12.e7
    vor $v11, $v31, $v12.e6
    .balign 8
first_ready:
    mfc0 t9, COP0_DMA_BUSY
    nop
    bnez t9, first_ready
    nop
down_tile:
    move t1, s2
    addiu s4, s4, -1
    beqz s4, down_math
    xori s7, s2, 0xa80
    addiu s0, s0, 1680
    mtc0 s7, COP0_DMA_SPADDR
    mtc0 s0, COP0_DMA_RAMADDR
    mtc0 a3, COP0_DMA_READ
down_math:
    move t0, zero
    ori t3, zero, 15
    addiu t6, t0, 1
    addiu t5, t0, 256
    addiu t4, t1, 1024
    addiu t7, t1, 1536
    lpv $v08, 0, 8, t6
    lpv $v09, 0, 0, t6
    lpv $v01, 0, 0, t0
    lpv $v25, 0, 8, t0
    vmulf $v24, $v08, $v12.e3
    addiu t6, t6, 16
    vmulf $v31, $v09, $v12.e1
    addiu t1, t1, 96
    vmacf $v19, $v08, $v12.e4
    vmulf $v26, $v25, $v12.e0
    vmulf $v31, $v25, $v12.e5
    luv $v09, 0, -64, t1
    vmacf $v28, $v08, $v12.e4
    luv $v20, 0, -16, t1
    vmulf $v31, $v01, $v12.e1
    luv $v02, 0, -56, t1
    vmacf $v07, $v25, $v12.e2
    luv $v14, 0, -96, t1
    vand $v04, $v09, $v10.e0
    luv $v22, 0, -24, t1
    vmulf $v31, $v01, $v12.e6
    luv $v18, 0, -32, t1
    vand $v16, $v20, $v10.e0
    addiu t0, t0, 16
    vand $v15, $v02, $v10.e1
    luv $v23, 0, -88, t1
    vmacf $v01, $v08, $v12.e7
    lsv $v25, 0, 0, t5
    vmudh $v31, $v14, $v26.e0
    lpv $v13, 0, -8, t1
    vmadh $v31, $v16, $v07.e7
    luv $v03, 0, -40, t1
    vand $v00, $v23, $v10.e0
    luv $v29, 0, -72, t1
    vmadh $v31, $v22, $v26.e6
    luv $v21, 0, -8, t1
    vmadh $v31, $v04, $v07.e3
    lpv $v08, 0, -32, t1
    vmadh $v31, $v11, $v25.e0
    addiu t5, t5, 2
    vmadh $v31, $v00, $v07.e1
    lpv $v17, 0, -56, t1
    vmadh $v31, $v03, $v26.e5
    luv $v27, 0, -48, t1
    vmadh $v31, $v23, $v26.e1
    vand $v25, $v21, $v10.e1
    vand $v16, $v17, $v10.e3
    lpv $v04, 0, -80, t1
    vmadh $v31, $v09, $v26.e3
    vand $v09, $v27, $v10.e0
    vand $v17, $v13, $v10.e3
    vmadh $v31, $v16, $v01.e2
    luv $v06, 0, -80, t1
    vmadh $v31, $v20, $v26.e7
    vmadh $v31, $v09, $v07.e4
    vmadh $v31, $v17, $v01.e6
    vand $v16, $v06, $v10.e1
    vmadh $v31, $v29, $v26.e2
    vmadh $v31, $v06, $v24.e0
    vmadh $v31, $v02, $v24.e2
    vmadh $v31, $v16, $v19.e0
    vmadh $v31, $v18, $v24.e4
    vand $v09, $v14, $v10.e0
    vmadh $v31, $v27, $v26.e4
    vand $v05, $v06, $v10.e2
    vand $v06, $v18, $v10.e1
    vand $v27, $v18, $v10.e2
    vand $v23, $v03, $v10.e0
    vand $v26, $v29, $v10.e0
    vand $v20, $v04, $v10.e3
    vand $v16, $v22, $v10.e0
    vmadh $v31, $v09, $v07.e0
    vmadh $v31, $v23, $v07.e5
    vmadh $v31, $v26, $v07.e2
    vand $v22, $v08, $v10.e3
    vmadh $v31, $v16, $v07.e6
    vmadh $v31, $v25, $v19.e6
    vand $v29, $v02, $v10.e2
    vmadh $v31, $v05, $v28.e0
    vmadh $v31, $v06, $v19.e4
    vand $v16, $v21, $v10.e2
    vmadh $v31, $v27, $v28.e4
    vmadh $v31, $v20, $v01.e0
    vmadh $v31, $v15, $v19.e2
    vmadh $v31, $v16, $v28.e6
    vmadh $v31, $v29, $v28.e2
    .balign 8
group_loop:
    vmadh $v31, $v22, $v01.e4
    lpv $v08, 0, 8, t6
    vmadh $v31, $v21, $v24.e6
    lpv $v09, 0, 0, t6
    vsar $v02, COP2_ACC_MD
    lpv $v01, 0, 0, t0
    vsar $v03, COP2_ACC_HI
    lpv $v25, 0, 8, t0
    vmulf $v24, $v08, $v12.e3
    addiu t6, t6, 16
    vmulf $v31, $v09, $v12.e1
    addiu t1, t1, 96
    vmacf $v19, $v08, $v12.e4
    sqv $v02, 0, -176, t1
    vmulf $v26, $v25, $v12.e0
    sqv $v03, 0, -192, t1
    vmulf $v31, $v25, $v12.e5
    luv $v09, 0, -64, t1
    vmacf $v28, $v08, $v12.e4
    luv $v20, 0, -16, t1
    vmulf $v31, $v01, $v12.e1
    luv $v02, 0, -56, t1
    vmacf $v07, $v25, $v12.e2
    luv $v14, 0, -96, t1
    vand $v04, $v09, $v10.e0
    luv $v22, 0, -24, t1
    vmulf $v31, $v01, $v12.e6
    luv $v18, 0, -32, t1
    vand $v16, $v20, $v10.e0
    addiu t0, t0, 16
    vand $v15, $v02, $v10.e1
    luv $v23, 0, -88, t1
    vmacf $v01, $v08, $v12.e7
    lsv $v25, 0, 0, t5
    vmudh $v31, $v14, $v26.e0
    lpv $v13, 0, -8, t1
    vmadh $v31, $v16, $v07.e7
    luv $v03, 0, -40, t1
    vand $v00, $v23, $v10.e0
    luv $v29, 0, -72, t1
    vmadh $v31, $v22, $v26.e6
    luv $v21, 0, -8, t1
    vmadh $v31, $v04, $v07.e3
    lpv $v08, 0, -32, t1
    vmadh $v31, $v11, $v25.e0
    addiu t5, t5, 2
    vmadh $v31, $v00, $v07.e1
    lpv $v17, 0, -56, t1
    vmadh $v31, $v03, $v26.e5
    luv $v27, 0, -48, t1
    vmadh $v31, $v23, $v26.e1
    addiu t3, t3, -1
    vand $v25, $v21, $v10.e1
    vand $v16, $v17, $v10.e3
    lpv $v04, 0, -80, t1
    vmadh $v31, $v09, $v26.e3
    vand $v09, $v27, $v10.e0
    vand $v17, $v13, $v10.e3
    vmadh $v31, $v16, $v01.e2
    luv $v06, 0, -80, t1
    vmadh $v31, $v20, $v26.e7
    vmadh $v31, $v09, $v07.e4
    vmadh $v31, $v17, $v01.e6
    vand $v16, $v06, $v10.e1
    vmadh $v31, $v29, $v26.e2
    vmadh $v31, $v06, $v24.e0
    vmadh $v31, $v02, $v24.e2
    vmadh $v31, $v16, $v19.e0
    vmadh $v31, $v18, $v24.e4
    vand $v09, $v14, $v10.e0
    vmadh $v31, $v27, $v26.e4
    vand $v05, $v06, $v10.e2
    vand $v06, $v18, $v10.e1
    vand $v27, $v18, $v10.e2
    vand $v23, $v03, $v10.e0
    vand $v26, $v29, $v10.e0
    vand $v20, $v04, $v10.e3
    vand $v16, $v22, $v10.e0
    vmadh $v31, $v09, $v07.e0
    vmadh $v31, $v23, $v07.e5
    vmadh $v31, $v26, $v07.e2
    vand $v22, $v08, $v10.e3
    vmadh $v31, $v16, $v07.e6
    vmadh $v31, $v25, $v19.e6
    vand $v29, $v02, $v10.e2
    vmadh $v31, $v05, $v28.e0
    vmadh $v31, $v06, $v19.e4
    vand $v16, $v21, $v10.e2
    vmadh $v31, $v27, $v28.e4
    vmadh $v31, $v20, $v01.e0
    vmadh $v31, $v15, $v19.e2
    vmadh $v31, $v16, $v28.e6
    bgtz t3, group_loop
    vmadh $v31, $v29, $v28.e2
    vmadh $v31, $v22, $v01.e4
    vmadh $v31, $v21, $v24.e6
    vsar $v02, COP2_ACC_MD
    vsar $v03, COP2_ACC_HI
    addiu t1, t1, 96
    sqv $v02, 0, -176, t1
    sqv $v03, 0, -192, t1
    lpv $v00, 0, 0, t7
    lqv $v01, 0, -1024, t4
    lqv $v02, 0, -1008, t4
    lpv $v03, 0, 8, t7
    lqv $v04, 0, -928, t4
    lqv $v05, 0, -912, t4
    lpv $v06, 0, 16, t7
    lqv $v07, 0, -832, t4
    vmudn $v31, $v02, $v00
    lqv $v08, 0, -816, t4
    vmadh $v31, $v01, $v00
    lpv $v09, 0, 24, t7
    lqv $v13, 0, -736, t4
    vmadn $v31, $v05, $v03
    lqv $v14, 0, -720, t4
    vmadh $v31, $v04, $v03
    lpv $v15, 0, 32, t7
    lqv $v16, 0, -640, t4
    vmadn $v31, $v08, $v06
    lqv $v17, 0, -624, t4
    vmadh $v31, $v07, $v06
    lpv $v18, 0, 40, t7
    lqv $v19, 0, -544, t4
    vmadn $v31, $v14, $v09
    lqv $v20, 0, -528, t4
    vmadh $v31, $v13, $v09
    lpv $v21, 0, 48, t7
    lqv $v22, 0, -448, t4
    vmadn $v31, $v17, $v15
    lqv $v23, 0, -432, t4
    vmadh $v31, $v16, $v15
    lpv $v24, 0, 56, t7
    lqv $v25, 0, -352, t4
    vmadn $v31, $v20, $v18
    lqv $v26, 0, -336, t4
    vmadh $v31, $v19, $v18
    lpv $v27, 0, 64, t7
    lqv $v28, 0, -256, t4
    vmadn $v31, $v23, $v21
    lqv $v29, 0, -240, t4
    vmadh $v31, $v22, $v21
    lpv $v30, 0, 72, t7
    lqv $v02, 0, -160, t4
    vmadn $v31, $v26, $v24
    lqv $v00, 0, -144, t4
    vmadh $v31, $v25, $v24
    lpv $v01, 0, 80, t7
    lqv $v05, 0, -64, t4
    vmadn $v31, $v29, $v27
    lqv $v03, 0, -48, t4
    vmadh $v31, $v28, $v27
    lpv $v04, 0, 88, t7
    lqv $v08, 0, 32, t4
    vmadn $v31, $v00, $v30
    lqv $v06, 0, 48, t4
    vmadh $v31, $v02, $v30
    lpv $v07, 0, 96, t7
    lqv $v14, 0, 128, t4
    vmadn $v31, $v03, $v01
    lqv $v09, 0, 144, t4
    vmadh $v31, $v05, $v01
    lpv $v13, 0, 104, t7
    lqv $v17, 0, 224, t4
    vmadn $v31, $v06, $v04
    lqv $v15, 0, 240, t4
    vmadh $v31, $v08, $v04
    lpv $v16, 0, 112, t7
    lqv $v20, 0, 320, t4
    vmadn $v31, $v09, $v07
    lqv $v18, 0, 336, t4
    vmadh $v31, $v14, $v07
    lpv $v19, 0, 120, t7
    lqv $v23, 0, 416, t4
    vmadn $v31, $v15, $v13
    lqv $v21, 0, 432, t4
    vmadh $v31, $v17, $v13
    vmadn $v31, $v18, $v16
    vmadh $v31, $v20, $v16
    vmadn $v31, $v21, $v19
    vmadh $v31, $v23, $v19
    vsar $v22, COP2_ACC_HI
    vsar $v26, COP2_ACC_MD
    addiu a0, s4, -3
    andi a1, s4, 3
    ori a2, zero, SP_WSTATUS_SET_SIG1
    vmudl $v31, $v26, $v12.e5
    vmadm $v31, $v22, $v12.e5
    vsar $v24, COP2_ACC_MD
    vsar $v25, COP2_ACC_LO
    move s2, s7
    addiu s3, s3, 32
    sqv $v24, 0, -32, s3
    sqv $v25, 0, -16, s3
done_read:
    mfc0 t9, COP0_DMA_BUSY
    nop
    bnez t9, done_read
    nop
    bnez a0, nosig
    addiu t8, s3, -128
    mtc0 a2, COP0_SP_STATUS
nosig:
    bnez a1, down_tile
    move t1, s2
    mtc0 t8, COP0_DMA_SPADDR
    mtc0 s1, COP0_DMA_RAMADDR
    mtc0 s5, COP0_DMA_WRITE
    bnez s4, down_tile
    addiu s1, s1, 384
done_write:
    mfc0 t9, COP0_DMA_BUSY
    nop
    bnez t9, done_write
    nop
    break
    nop
    .balign 8
/* Author · Codex GPT-6 · 01a2cd09-4ef9-7771-b952-2640331c5670, on the program of q6_strip_scheduled.S */
