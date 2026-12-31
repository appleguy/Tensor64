/* First pass of the output layer: the top two bits of the weights. Two rows share each
 * 16-bit lane, so a multiply does four weights of eight lanes; the scheduler
 * paired the instructions. One packet: 41,747 cycles in the simulator with DMA
 * contention. Data layout: ../tinybrain_staged_native/top_bits_head.py. DMEM: 0x000 coefficients,
 * 0x600 biases, 0x6c0 constants, 0x6d0 three slab factors and the threshold, 0x700 and
 * 0x990 tiles, 0xc20 scores, 0xe20 flags, 0xfc0 packet, output, blocks. The checked-in
 * words are top_bits_words.inc. */
#include <rsp.inc>
.set noreorder
.text
.balign 32
.globl entry
entry:
    lw s0, 0xfc0(zero)
    lw s1, 0xfc4(zero)
    lw s4, 0xfc8(zero)
    addiu t0, zero, 0x6c0
    lqv $v20, 0, 0, t0
    lqv $v21, 0, 16, t0
    addiu s2, zero, 0x700
    addiu s3, zero, 0xc20
    addiu a0, zero, 0xe20
    vxor $v31, $v31, $v31
    sll t1, s4, 2
    sll s4, s4, 1
    addu s4, s4, t1
    vor $v30, $v31, $v20.e3
    vor $v27, $v31, $v20.e4
    vxor $v28, $v28, $v28
    vxor $v29, $v29, $v29
    mtc0 s2, COP0_DMA_SPADDR
    mtc0 s0, COP0_DMA_RAMADDR
    addiu t9, zero, 655
    mtc0 t9, COP0_DMA_READ
block:
    move s5, zero
    move s6, zero
    addiu s7, zero, 0x600
    addiu a1, zero, 0xe40
    addiu a2, zero, 0x6d0
tile:
    mfc0 t9, COP0_DMA_BUSY
    nop
    bnez t9, tile
    nop
    addiu s4, s4, -1
    beqz s4, 1f
    xori s8, s2, 3728
    addiu s0, s0, 656
    mtc0 s8, COP0_DMA_SPADDR
    mtc0 s0, COP0_DMA_RAMADDR
    addiu t9, zero, 655
    mtc0 t9, COP0_DMA_READ
1:
    move t0, s6
    move t1, s2
    addiu t6, s2, 1
    move t5, s7
    addiu t4, s2, 528
    addiu t3, zero, 7
    addiu s6, s6, 256
    addiu s7, s7, 32
    addiu t2, s2, 513
    lqv $v23, 0, 0, t1
    lqv $v11, 0, 48, t1
    ldv $v16, 0, 16, t6
    ldv $v10, 0, 48, t6
    vand $v19, $v23, $v20.e1
    ldv $v16, 8, 24, t6
    vand $v09, $v11, $v20.e0
    ldv $v12, 0, 32, t6
    llv $v24, 0, 0, t5
    lqv $v13, 0, 32, t1
    vand $v14, $v16, $v20.e1
    lqv $v01, 0, 0, t0
    vand $v07, $v11, $v20.e1
    lqv $v00, 0, 16, t0
    lqv $v17, 0, 16, t1
    vmudh $v31, $v30, $v24.e0
    ldv $v22, 0, 0, t6
    vmadh $v31, $v14, $v01.e7
    ldv $v12, 8, 40, t6
    ldv $v22, 8, 8, t6
    ldv $v10, 8, 56, t6
    vmadh $v31, $v27, $v24.e1
    addiu t0, t0, 32
    vand $v11, $v12, $v20.e1
    addiu t1, t1, 64
    vand $v15, $v17, $v20.e0
    addiu t4, t4, 16
    vand $v14, $v17, $v20.e1
    lpv $v05, 0, -8, t4
    vand $v17, $v22, $v20.e1
    addiu t6, t6, 64
    vand $v18, $v22, $v20.e0
    addiu t5, t5, 4
    vmadh $v31, $v11, $v00.e3
    vmadh $v31, $v07, $v00.e5
    lpv $v06, 0, -16, t4
    vmadh $v31, $v14, $v01.e5
    vmadh $v31, $v09, $v00.e4
    vmadh $v31, $v17, $v01.e3
    vand $v07, $v10, $v20.e1
    vmadh $v31, $v18, $v01.e2
    vmadh $v31, $v15, $v01.e4
    vand $v11, $v13, $v20.e1
    vmadh $v31, $v19, $v01.e1
    vand $v08, $v10, $v20.e0
    vand $v17, $v23, $v20.e0
    vmadh $v31, $v07, $v00.e7
    vmadh $v31, $v11, $v00.e1
    vand $v14, $v16, $v20.e0
    vand $v09, $v12, $v20.e0
    vand $v12, $v13, $v20.e0
    vmadh $v31, $v17, $v01.e0
    vmadh $v31, $v08, $v00.e6
    vmadh $v31, $v09, $v00.e2
.balign 8
group_loop:
    vmadh $v31, $v14, $v01.e6
    lqv $v23, 0, 0, t1
    vmadh $v31, $v12, $v00.e0
    lqv $v11, 0, 48, t1
    vsar $v07, COP2_ACC_MD
    ldv $v16, 0, 16, t6
    vsar $v08, COP2_ACC_HI
    ldv $v10, 0, 48, t6
    vand $v19, $v23, $v20.e1
    ldv $v16, 8, 24, t6
    vand $v09, $v11, $v20.e0
    ldv $v12, 0, 32, t6
    vmulf $v04, $v07, $v20.e2
    llv $v24, 0, 0, t5
    vmulf $v02, $v08, $v05
    lqv $v13, 0, 32, t1
    vand $v14, $v16, $v20.e1
    lqv $v01, 0, 0, t0
    vand $v07, $v11, $v20.e1
    lqv $v00, 0, 16, t0
    vmulf $v03, $v04, $v06
    lqv $v17, 0, 16, t1
    vmudh $v31, $v30, $v24.e0
    ldv $v22, 0, 0, t6
    vmadh $v31, $v14, $v01.e7
    ldv $v12, 8, 40, t6
    vadd $v29, $v29, $v02
    ldv $v22, 8, 8, t6
    vadd $v28, $v28, $v03
    ldv $v10, 8, 56, t6
    vmadh $v31, $v27, $v24.e1
    addiu t0, t0, 32
    vand $v11, $v12, $v20.e1
    addiu t1, t1, 64
    vand $v15, $v17, $v20.e0
    addiu t4, t4, 16
    vand $v14, $v17, $v20.e1
    lpv $v05, 0, -8, t4
    vand $v17, $v22, $v20.e1
    addiu t6, t6, 64
    vand $v18, $v22, $v20.e0
    addiu t5, t5, 4
    vmadh $v31, $v11, $v00.e3
    addiu t3, t3, -1
    vmadh $v31, $v07, $v00.e5
    lpv $v06, 0, -16, t4
    vmadh $v31, $v14, $v01.e5
    vmadh $v31, $v09, $v00.e4
    vmadh $v31, $v17, $v01.e3
    vand $v07, $v10, $v20.e1
    vmadh $v31, $v18, $v01.e2
    vmadh $v31, $v15, $v01.e4
    vand $v11, $v13, $v20.e1
    vmadh $v31, $v19, $v01.e1
    vand $v08, $v10, $v20.e0
    vand $v17, $v23, $v20.e0
    vmadh $v31, $v07, $v00.e7
    vmadh $v31, $v11, $v00.e1
    vand $v14, $v16, $v20.e0
    vand $v09, $v12, $v20.e0
    vand $v12, $v13, $v20.e0
    vmadh $v31, $v17, $v01.e0
    vmadh $v31, $v08, $v00.e6
    bgtz t3, group_loop
    vmadh $v31, $v09, $v00.e2
    vmadh $v31, $v14, $v01.e6
    vmadh $v31, $v12, $v00.e0
    vsar $v07, COP2_ACC_MD
    vsar $v08, COP2_ACC_HI
    nop
    nop
    vmulf $v04, $v07, $v20.e2
    vmulf $v02, $v08, $v05
    nop
    nop
    vmulf $v03, $v04, $v06
    nop
    nop
    vadd $v29, $v29, $v02
    vadd $v28, $v28, $v03
    addiu t0, t0, 32
    addiu t1, t1, 64
    addiu t4, t4, 16
    nop
    addiu t6, t6, 64
    addiu t5, t5, 4
    lqv $v00, 0, 0, t2
    lbv $v00, 15, -1, t2
    nop
    nop
    sqv $v00, 0, 0, a1
    andi t9, s5, 1
    beqz t9, next
    addiu a1, a1, 16
    lsv $v01, 0, 0, a2
    addiu a2, a2, 2
    nop
    vmulf $v02, $v28, $v01.e0
    vmulf $v03, $v29, $v01.e0
    vxor $v28, $v28, $v28
    vxor $v29, $v29, $v29
    nop
    sqv $v02, 0, 0, a1
    sqv $v03, 0, 16, a1
    addiu a1, a1, 32
next:
    addiu s5, s5, 1
    addiu t9, zero, 6
    bne s5, t9, tile
    move s2, s8
    addiu t7, zero, 0xe40
    lqv $v00, 0, 0, t7
    lqv $v01, 0, 32, t7
    lqv $v02, 0, 16, t7
    lqv $v03, 0, 48, t7
    lqv $v04, 0, 64, t7
    vmudh $v31, $v01, $v00
    lqv $v05, 0, 96, t7
    lqv $v06, 0, 80, t7
    lqv $v07, 0, 112, t7
    lqv $v08, 0, 128, t7
    vmadh $v31, $v05, $v04
    lqv $v09, 0, 160, t7
    lqv $v10, 0, 144, t7
    lqv $v11, 0, 176, t7
    nop
    vmadh $v31, $v09, $v08
    vsar $v12, COP2_ACC_HI
    vsar $v13, COP2_ACC_MD
    nop
    nop
    nop
    vmudn $v31, $v13, $v20.e5
    vmadh $v14, $v12, $v20.e5
    nop
    nop
    nop
    vge $v31, $v14, $v21.e3
    sqv $v14, 0, 0, s3
    cfc2 t0, COP2_CTRL_VCC
    vnop
    vmudh $v31, $v03, $v02
    vmadh $v31, $v07, $v06
    vmadh $v31, $v11, $v10
    vsar $v15, COP2_ACC_HI
    vsar $v16, COP2_ACC_MD
    nop
    nop
    nop
    vmudn $v31, $v16, $v20.e5
    vmadh $v17, $v15, $v20.e5
    nop
    nop
    nop
    vge $v31, $v17, $v21.e3
    sqv $v17, 0, 16, s3
    cfc2 t1, COP2_CTRL_VCC
    andi t0, t0, 0xff
    andi t1, t1, 0xff
    sll t1, t1, 8
    or t0, t0, t1
    sh t0, 0(a0)
    addiu a0, a0, 2
    bnez s4, block
    addiu s3, s3, 32
    addiu s3, zero, 0xc20
    mtc0 s3, COP0_DMA_SPADDR
    mtc0 s1, COP0_DMA_RAMADDR
    addiu t9, zero, 543
    mtc0 t9, COP0_DMA_WRITE
last:
    mfc0 t9, COP0_DMA_BUSY
    nop
    bnez t9, last
    nop
    break
    nop
.balign 8
/* Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c */
