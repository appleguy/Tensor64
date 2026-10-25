#include <rsp.inc>
.set noreorder
.set at
.text
.globl _start
.macro unpack_preloaded

    # Nibble 0 (bits 0..3): $v03 is ready (4 cycles since load)
    vand  $v00, $v03, $v24
    vand  $v04, $v07, $v24
    vand  $v08, $v11, $v24
    vand  $v12, $v15, $v24

    # Nibble 1 (bits 4..7): issue multiply shifts
    vmudl $v01, $v03, $v25
    vmudl $v05, $v07, $v25
    vmudl $v09, $v11, $v25
    vmudl $v13, $v15, $v25

    # Mask Nibble 1: $v01 ready (4 cycles since vmudl)
    vand  $v01, $v01, $v24
    vand  $v05, $v05, $v24
    vand  $v09, $v09, $v24
    vand  $v13, $v13, $v24

    # Nibble 2 (bits 8..11): issue multiply shifts
    vmudl $v02, $v03, $v26
    vmudl $v06, $v07, $v26
    vmudl $v10, $v11, $v26
    vmudl $v14, $v15, $v26

    # Mask Nibble 2: $v02 ready (4 cycles since vmudl)
    vand  $v02, $v02, $v24
    vand  $v06, $v06, $v24
    vand  $v10, $v10, $v24
    vand  $v14, $v14, $v24

    # Nibble 3 (bits 12..15): final multiply shift
    vmudl $v03, $v03, $v27
    vmudl $v07, $v07, $v27
    vmudl $v11, $v11, $v27
    vmudl $v15, $v15, $v27

.endm
_start:
    # No RSP DMA or CPU interaction during the stopwatch window.
    # CPU prepopulates DMEM with ACT, scales, zero-point sum, weights, OUT.
    lw s1, 0x180(zero)
    lw s2, 0x184(zero)
    lw s3, 0x188(zero)
    lw s5, 0x18c(zero)
    li s6, 8
.Louter:
.Ldma_wait:
    mfc0 t2, COP0_SP_STATUS
    andi t2, t2, (SP_STATUS_DMA_BUSY | SP_STATUS_DMA_FULL)
    bnez t2, .Ldma_wait
    nop
    move s0, s2
    li s4, 0x800
    li t0, 1023
    move t1, zero
    jal DMAInAsync
    nop
    move s0, s3
    li s4, 0xc00
    li t0, 127
    move t1, zero
    jal DMAInAsync
    nop
    li t8, 0x400
    li t5, 0x0c0
    li t9, 0x0c0
    li t4, 0x080
    li t6, 4
    lw t2, 0x090(zero)
    sll t2, t2, 3
    sra t3, t2, 16
    lhu t7, 0(t4)
    vxor $v00, $v00, $v00
    li t0, 0x0c0
    sqv $v00, 0, 0x00, t0
    sqv $v00, 0, 0x10, t0
    sqv $v00, 0, 0x20, t0
    sqv $v00, 0, 0x30, t0
    sqv $v00, 0, 0x40, t0
    sqv $v00, 0, 0x50, t0
    sqv $v00, 0, 0x60, t0
    sqv $v00, 0, 0x70, t0
    li t0, 0x300
    lqv $v24, 0, 0x00, t0
    lqv $v25, 0, 0x10, t0
    lqv $v26, 0, 0x20, t0
    lqv $v27, 0, 0x30, t0
    li t0, 0
    lqv $v16, 0, 0x00, t0
    lqv $v17, 0, 0x10, t0
    lqv $v18, 0, 0x20, t0
    lqv $v19, 0, 0x30, t0
    lqv $v20, 0, 0x40, t0
    lqv $v21, 0, 0x50, t0
    lqv $v22, 0, 0x60, t0
    lqv $v23, 0, 0x70, t0
    lqv $v03, 0, 0x00, t8
    lqv $v07, 0, 0x10, t8
    lqv $v11, 0, 0x20, t8
    lqv $v15, 0, 0x30, t8
    .align 3
.Lbatch_inner_block:

 unpack_preloaded
 vmudh $v28, $v00, $v16.e0
 vmadh $v28, $v01, $v16.e1
 vmadh $v28, $v02, $v16.e2
 vmadh $v28, $v03, $v16.e3
 lqv $v03, 0, 0x40, t8
 vmadh $v28, $v04, $v16.e4
 vmadh $v28, $v05, $v16.e5
 vmadh $v28, $v06, $v16.e6
 vmadh $v28, $v07, $v16.e7
 lqv $v07, 0, 0x50, t8
 vmadh $v28, $v08, $v17.e0
 vmadh $v28, $v09, $v17.e1
 vmadh $v28, $v10, $v17.e2
 vmadh $v28, $v11, $v17.e3
 lqv $v11, 0, 0x60, t8
 vmadh $v28, $v12, $v17.e4
 vmadh $v28, $v13, $v17.e5
 vmadh $v28, $v14, $v17.e6
 vmadh $v28, $v15, $v17.e7
 lqv $v15, 0, 0x70, t8
 vsar $v29, COP2_ACC_MD
 vsar $v30, COP2_ACC_HI
 unpack_preloaded
 vmudh $v28, $v00, $v18.e0
 vmadh $v28, $v01, $v18.e1
 vmadh $v28, $v02, $v18.e2
 vmadh $v28, $v03, $v18.e3
 lqv $v03, 0, 0x80, t8
 vmadh $v28, $v04, $v18.e4
 vmadh $v28, $v05, $v18.e5
 vmadh $v28, $v06, $v18.e6
 vmadh $v28, $v07, $v18.e7
 lqv $v07, 0, 0x90, t8
 vmadh $v28, $v08, $v19.e0
 vmadh $v28, $v09, $v19.e1
 vmadh $v28, $v10, $v19.e2
 vmadh $v28, $v11, $v19.e3
 lqv $v11, 0, 0xa0, t8
 vmadh $v28, $v12, $v19.e4
 vmadh $v28, $v13, $v19.e5
 vmadh $v28, $v14, $v19.e6
 vmadh $v28, $v15, $v19.e7
 lqv $v15, 0, 0xb0, t8
 vsar $v28, COP2_ACC_MD
 vsar $v31, COP2_ACC_HI
 vaddc $v29, $v29, $v28
 vadd  $v30, $v30, $v31
 unpack_preloaded
 vmudh $v28, $v00, $v20.e0
 vmadh $v28, $v01, $v20.e1
 vmadh $v28, $v02, $v20.e2
 vmadh $v28, $v03, $v20.e3
 lqv $v03, 0, 0xc0, t8
 vmadh $v28, $v04, $v20.e4
 vmadh $v28, $v05, $v20.e5
 vmadh $v28, $v06, $v20.e6
 vmadh $v28, $v07, $v20.e7
 lqv $v07, 0, 0xd0, t8
 vmadh $v28, $v08, $v21.e0
 vmadh $v28, $v09, $v21.e1
 vmadh $v28, $v10, $v21.e2
 vmadh $v28, $v11, $v21.e3
 lqv $v11, 0, 0xe0, t8
 vmadh $v28, $v12, $v21.e4
 vmadh $v28, $v13, $v21.e5
 vmadh $v28, $v14, $v21.e6
 vmadh $v28, $v15, $v21.e7
 lqv $v15, 0, 0xf0, t8
 vsar $v28, COP2_ACC_MD
 vsar $v31, COP2_ACC_HI
 vaddc $v29, $v29, $v28
 vadd  $v30, $v30, $v31
 unpack_preloaded
 vmudh $v28, $v00, $v22.e0
 vmadh $v28, $v01, $v22.e1
 vmadh $v28, $v02, $v22.e2
 vmadh $v28, $v03, $v22.e3
 lqv $v03, 0, 0x100, t8
 vmadh $v28, $v04, $v22.e4
 vmadh $v28, $v05, $v22.e5
 vmadh $v28, $v06, $v22.e6
 vmadh $v28, $v07, $v22.e7
 lqv $v07, 0, 0x110, t8
 vmadh $v28, $v08, $v23.e0
 vmadh $v28, $v09, $v23.e1
 vmadh $v28, $v10, $v23.e2
 vmadh $v28, $v11, $v23.e3
 lqv $v11, 0, 0x120, t8
 vmadh $v28, $v12, $v23.e4
 vmadh $v28, $v13, $v23.e5
 vmadh $v28, $v14, $v23.e6
 vmadh $v28, $v15, $v23.e7
 lqv $v15, 0, 0x130, t8
 vsar $v28, COP2_ACC_MD
 vsar $v31, COP2_ACC_HI
 vaddc $v29, $v29, $v28
 vadd  $v30, $v30, $v31

 # Exact scale split: S=512*q+u, r=128*u (unsigned16).
 # VMUDL initializes floor(Dlo*r/65536); the three signed mixed
 # accumulates add Dhi*r + Dlo*q + (Dhi*q<<16).
 # Thus ACC=floor(D*S/512), without reconstructing/shifting D*S.
 # Preserve next tile's v03/v07/v11/v15 throughout.
 mtc2 t2, $v08.e0
 mtc2 t3, $v09.e0
 andi t0, t7, 511
 sll t0, t0, 7
 mtc2 t0, $v01.e0
 srl t7, t7, 9
 mtc2 t7, $v02.e0
 vsubc $v29, $v29, $v08.e0
 vsub $v30, $v30, $v09.e0
 lqv $v04, 0, 0x00, t5
 lqv $v05, 0, 0x10, t5
 vmudl $v28, $v29, $v01.e0
 vmadm $v28, $v30, $v01.e0
 vmadn $v28, $v29, $v02.e0
 vmadh $v28, $v30, $v02.e0
 vsar $v12, COP2_ACC_LO
 vsar $v14, COP2_ACC_MD
 # SGI guide Rev1.0 pp39/43: preserve 4-cycle VU dependencies,
 # fill their issue gaps with pointer work and the next scale load.
 addiu t4, 2
 addiu t8, 256
 addiu t6, -1
 vaddc $v12, $v12, $v04
 addiu t5, 32
 vadd $v14, $v14, $v05
 addiu t9, 32
 lhu t7, 0(t4)              # last iteration reads an unused in-DMEM word
 sqv $v12, 0, -0x20, t9
 bnez t6, .Lbatch_inner_block
 sqv $v14, 0, -0x10, t9    # safe on both branch outcomes

    addiu s6, -1
    bnez s6, .Lskip_out
    nop
    move s0, s5
    li s4, 0x0c0
    li t0, 127
    move t1, zero
    jal DMAOutAsync
    nop
    li s6, 8
.Lskip_out:
    addiu s1, -1
    bnez s1, .Louter
    nop
    jal DMAWaitIdle
    nop
    break
    nop
#include <rsp_dma.inc>

.data
.align 3
.word 0, 0
