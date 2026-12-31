# 768 input codes to 256 sums; formats: ../tinybrain_staged_native/preview_head.py. Written by a scheduler for dual issue.
#include <rsp.inc>
.set noreorder
.text
.balign 32
.globl entry
entry:
    lw s0, 0xfc0(zero)
    lw s1, 0xfc4(zero)
    lw s4, 0xfc8(zero)
    addiu t0, zero, 0xe80
    lqv $v30, 0, 0, t0
    addiu s2, zero, 0x600
    vxor $v29, $v29, $v29
    mtc0 s2, COP0_DMA_SPADDR
    mtc0 s0, COP0_DMA_RAMADDR
    addiu t9, zero, 1023
    mtc0 t9, COP0_DMA_READ
outputs:
    addiu s5, zero, 3
    move s6, zero
    addiu s3, zero, 0xe00
tile:
    mfc0 t9, COP0_DMA_BUSY
    nop
    bnez t9, tile
    nop
    addiu s4, s4, -1
    beqz s4, 1f
    xori s8, s2, 3072
    addiu s0, s0, 1024
    mtc0 s8, COP0_DMA_SPADDR
    mtc0 s0, COP0_DMA_RAMADDR
    addiu t9, zero, 1023
    mtc0 t9, COP0_DMA_READ
1:
    move t0, s6
    move t1, s2
    addiu t3, zero, 16
    vmudh $v31, $v29, $v29
    .balign 8
inputs:
    lqv $v00, 0, 0, t0
    luv $v01, 0, 0, t1
    luv $v02, 0, 8, t1
    luv $v03, 0, 16, t1
    luv $v04, 0, 24, t1
    vand $v05, $v01, $v30.e0
    lqv $v06, 0, 16, t0
    vand $v07, $v01, $v30.e1
    luv $v08, 0, 32, t1
    vand $v09, $v02, $v30.e0
    luv $v10, 0, 40, t1
    vand $v11, $v02, $v30.e1
    luv $v12, 0, 48, t1
    vand $v13, $v03, $v30.e0
    luv $v14, 0, 56, t1
    vand $v15, $v03, $v30.e1
    vand $v16, $v04, $v30.e0
    vand $v17, $v04, $v30.e1
    vmadh $v31, $v05, $v00.e0
    vmadh $v31, $v07, $v00.e1
    vmadh $v31, $v09, $v00.e2
    vmadh $v31, $v11, $v00.e3
    vand $v18, $v08, $v30.e0
    vand $v19, $v08, $v30.e1
    vand $v20, $v10, $v30.e0
    vand $v21, $v10, $v30.e1
    vmadh $v31, $v13, $v00.e4
    vmadh $v31, $v15, $v00.e5
    vmadh $v31, $v16, $v00.e6
    vmadh $v31, $v17, $v00.e7
    vand $v22, $v12, $v30.e0
    vand $v23, $v12, $v30.e1
    vand $v24, $v14, $v30.e0
    vand $v25, $v14, $v30.e1
    vmadh $v31, $v18, $v06.e0
    vmadh $v31, $v19, $v06.e1
    vmadh $v31, $v20, $v06.e2
    vmadh $v31, $v21, $v06.e3
    vmadh $v31, $v22, $v06.e4
    vmadh $v31, $v23, $v06.e5
    vmadh $v31, $v24, $v06.e6
    vmadh $v31, $v25, $v06.e7
    addiu t3, t3, -1
    addiu t0, t0, 32
    bgtz t3, inputs
    addiu t1, t1, 64
    vsar $v00, COP2_ACC_HI
    vsar $v01, COP2_ACC_MD
    addiu s6, s6, 512
    addiu s5, s5, -1
    sqv $v00, 0, 0, s3
    sqv $v01, 0, 16, s3
    addiu s3, s3, 32
    bnez s5, tile
    move s2, s8
written:
    mfc0 t9, COP0_DMA_BUSY
    nop
    bnez t9, written
    nop
    addiu s3, zero, 0xe00
    mtc0 s3, COP0_DMA_SPADDR
    mtc0 s1, COP0_DMA_RAMADDR
    addiu t9, zero, 95
    mtc0 t9, COP0_DMA_WRITE
    bnez s4, outputs
    addiu s1, s1, 96
last:
    mfc0 t9, COP0_DMA_BUSY
    nop
    bnez t9, last
    nop
    break
    nop
.balign 8

# Author: t64-kernels, Claude Opus 5.6, session 0adf7647-0c74-42ef-8b6b-1d5158d90c6c
