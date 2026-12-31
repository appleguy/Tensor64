/* One Q4 64-row band, summed on the RSP. Same tile as q4_strip.S, but the
 * trailers hold signed 16-bit multipliers (q4_fold.py), so each tile adds
 * alpha * (P*A + N*B) to eight 32-bit row sums and nothing returns until
 * the band ends. run_q4_fold.py links the affine tile after this driver
 * and replaces its four stores and BREAK with q4f_fold below.
 *
 * DMEM: activation 000-20f, weight banks 210-6af and 6b0-b4f (trailers
 * included), row sums c00-cff, last tile's P multipliers d00-d0f,
 * constants fa0, alphas fb0, configuration fc0. */
#include <rsp.inc>
.set noreorder
.set noat
.text
.balign 8
.globl q4f_entry
q4f_entry:
    lw s0, 0xfc0(zero)       /* physical tile base */
    lw s1, 0xfc4(zero)       /* prepared slab base */
    lw s2, 0xfc8(zero)       /* 272-byte return */
    lw s5, 0xfcc(zero)       /* two or three slabs */
    ori s3, zero, 0x210
    sll s5, s5, 3            /* remaining tiles */
    ori a0, zero, 0xfae      /* alpha of the current slab, minus 2 */
    ori a1, zero, 8
    sw zero, 0xfc0(zero)
    sw a1, 0xfcc(zero)
    mtc0 s3, COP0_DMA_SPADDR
    mtc0 s0, COP0_DMA_RAMADDR
    ori t9, zero, 1183
    mtc0 t9, COP0_DMA_READ
    vxor $v00, $v00, $v00
    ori s4, zero, 0xc00
    ori t8, zero, 0xd00
q4f_clear:
    sqv $v00, 0, 0, s4
    addiu s4, s4, 16
    bne s4, t8, q4f_clear
    nop
    jal q4f_idle
    nop

q4f_loop:
    andi t8, s5, 7
    bnez t8, q4f_next
    nop
    /* A new slab. The prior tile has finished with the activation plane. */
    mtc0 zero, COP0_DMA_SPADDR
    mtc0 s1, COP0_DMA_RAMADDR
    ori t9, zero, 527
    mtc0 t9, COP0_DMA_READ
    addiu a0, a0, 2
    ori s4, zero, 0xc00
    jal q4f_idle
    addiu s1, s1, 528
q4f_next:
    addiu t8, s5, -1
    beqz t8, q4f_math
    nop
    xori t8, s3, 0x4a0       /* 210 <-> 6b0 */
    mtc0 t8, COP0_DMA_SPADDR
    addiu s0, s0, 1184
    mtc0 s0, COP0_DMA_RAMADDR
    ori t9, zero, 1183
    mtc0 t9, COP0_DMA_READ
q4f_math:
    sw s3, 0xfc4(zero)
    jal affine_entry
    nop
    jal q4f_idle
    addiu s5, s5, -1
    addiu s4, s4, 32
    bnez s5, q4f_loop
    xori s3, s3, 0x4a0

    /* Planar halves to 32-bit words, so the CPU loads each sum once. */
    ori s4, zero, 0xc00
    ori t8, zero, 0xd00
q4f_words:
    lqv $v00, 0, 0, s4
    lqv $v01, 0, 16, s4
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
    addiu s4, s4, 32
    bne s4, t8, q4f_words
    nop

    ori t8, zero, 0xc00
    mtc0 t8, COP0_DMA_SPADDR
    mtc0 s2, COP0_DMA_RAMADDR
    ori t9, zero, 271
    mtc0 t9, COP0_DMA_WRITE
    jal q4f_idle
    nop
    sw s2, 0xfd0(zero)       /* the return for this address is complete */
    break
    nop

q4f_idle:
    mfc0 t7, COP0_DMA_BUSY
    nop
    bnez t7, q4f_idle
    nop
    mfc0 t7, COP0_DMA_FULL
    nop
    bnez t7, q4f_idle
    nop
    jr ra
    nop

/* On entry v21:v22 = A, v23:v24 = B, t1 = bank + 1024. */
.macro q4f_fold
    lqv $v00, 0, 128, t1     /* P */
    lqv $v01, 0, 144, t1     /* N, already negated */
    lsv $v02, 0, 0, a0
    lqv $v05, 0, 0, s4
    lqv $v06, 0, 16, s4
    ori t8, zero, 0xd00
    vmudn $v31, $v22, $v00
    vmadh $v31, $v21, $v00
    vmadn $v31, $v24, $v01
    vmadh $v31, $v23, $v01
    vsar $v03, COP2_ACC_HI
    vsar $v04, COP2_ACC_MD
    sqv $v00, 0, 0, t8       /* the last tile's copy carries the exponent */
    nop
    nop
    vmudn $v31, $v04, $v02.e0
    vmadh $v31, $v03, $v02.e0
    vsar $v07, COP2_ACC_HI
    vsar $v08, COP2_ACC_MD
    nop
    nop
    nop
    vaddc $v06, $v06, $v08
    vadd $v05, $v05, $v07
    nop
    nop
    sqv $v06, 0, 16, s4
    jr ra
    sqv $v05, 0, 0, s4
.endm
.balign 32
