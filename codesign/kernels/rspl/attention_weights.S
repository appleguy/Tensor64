/* Score input: [position tile][query][8 high halfwords, 8 low halfwords].
 * Resident: scores at 0, scales at 0x800, weights at 0xa00, receipts at
 * 0xe00. The launch DMA moves only the padded count for each history array. */
#include <rsp.inc>
.set noreorder
.text
.balign 8
entry:
    vxor $v00, $v00, $v00
    ctc2 zero, $0
    addiu t0, zero, 1381
    addiu t1, zero, 7766
    addiu t2, zero, 22705
    addiu t3, zero, 32767
    mtc2 t0, $v24.e0
    mtc2 t1, $v25.e0
    mtc2 t2, $v26.e0
    mtc2 t3, $v27.e0
    vor $v24, $v00, $v24.e0
    vor $v25, $v00, $v25.e0
    vor $v26, $v00, $v26.e0
    vor $v27, $v00, $v27.e0
    lw s0, 0xff0(zero)
    lw s1, 0xff4(zero)
    lw s2, 0xff8(zero)
    lw s3, 0xffc(zero)
    lw t0, 0xfe0(zero)
    addiu t1, s2, 7
    andi t1, t1, 0xfff8
    sll t2, t1, 2
    sll s4, s3, 5
    move t3, t2
    addiu t4, s3, -1
size_scores:
    beqz t4, input_scales
    nop
    addu t3, t3, t2
    b size_scores
    addiu t4, t4, -1
input_scales:
    addiu t4, zero, 0x800
    mtc0 t4, COP0_DMA_SPADDR
    mtc0 s0, COP0_DMA_RAMADDR
    addiu t2, t2, -1
    mtc0 t2, COP0_DMA_READ
    mtc0 zero, COP0_DMA_SPADDR
    mtc0 t0, COP0_DMA_RAMADDR
    addiu t3, t3, -1
    mtc0 t3, COP0_DMA_READ
    sll s5, t1, 1
    sll t2, s2, 2
    addu t2, t2, t4
scales_ready:
    mfc0 t9, COP0_DMA_BUSY
    nop
    bnez t9, scales_ready
    move a0, zero
fold_scales:
    lw t0, 0(t4)
    addiu t4, t4, 4
    sra t1, t0, 31
    xor t0, t0, t1
    bne t4, t2, fold_scales
    or a0, a0, t0
    srl a0, a0, 1
    bgezal zero, fixed_shift
    addiu a1, zero, 14
    move s6, v0
    move s7, zero
    addiu gp, zero, 0xa00
    addiu fp, zero, 0xe00
query:
    lui sp, 0x8000
    move t4, s7
    move t5, s2
    move t6, zero
max_score:
    lh t0, 0(t4)
    lhu t1, 16(t4)
    sll t0, t0, 16
    or t0, t0, t1
    slt t1, sp, t0
    beqz t1, keep_max
    addiu t5, t5, -1
    move sp, t0
keep_max:
    addiu t6, t6, 2
    andi t6, t6, 15
    bnez t6, next_max
    addiu t4, t4, 2
    addu t4, t4, s4
    addiu t4, t4, -16
next_max:
    bnez t5, max_score
    nop

    move a0, s7
    move a1, gp
    addu a2, gp, s5
    addiu a3, zero, 0x800
    move k0, zero
    move k1, s2
weight_tile:
    addiu t0, zero, 0xe20
    move t4, a0
    addiu t5, a0, 16
fill:
    lh t1, 0(t4)
    lhu t2, 16(t4)
    lw t3, 0(a3)
    sll t1, t1, 16
    or t1, t1, t2
    subu t1, sp, t1
    srl t1, t1, 5
    sltiu t2, t1, 32767
    bnez t2, delta_ok
    sllv t3, t3, s6
    addiu t1, zero, 32767
delta_ok:
    bgtz k1, live
    sra t3, t3, 16
    move t3, zero
live:
    sh t1, 0(t0)
    sh t3, 16(t0)
    addiu a3, a3, 4
    addiu t0, t0, 2
    addiu t4, t4, 2
    bne t4, t5, fill
    addiu k1, k1, -1
    addiu t0, zero, 0xe20
    bgezal zero, attention_weights
    move t1, a1
    addiu t4, zero, 0xe40
    addiu t5, zero, 0xe50
    addiu t6, k1, 8
sum_tile:
    beqz t6, sum_done
    lhu t7, 0(t4)
    addu k0, k0, t7
    addiu t4, t4, 2
    bne t4, t5, sum_tile
    addiu t6, t6, -1
sum_done:
    addu a0, a0, s4
    addiu a1, a1, 16
    bne a1, a2, weight_tile
    nop
    sw k0, 0(fp)
    sw s6, 4(fp)
    addiu fp, fp, 8
    addiu s3, s3, -1
    addu gp, gp, s5
    bnez s3, query
    addiu s7, s7, 32

    addiu t0, zero, 0xa00
    subu t1, gp, t0
    mtc0 t0, COP0_DMA_SPADDR
    mtc0 s1, COP0_DMA_RAMADDR
    addiu t1, t1, -1
    mtc0 t1, COP0_DMA_WRITE
    addiu t0, zero, 0xe00
    subu t1, fp, t0
    lw t2, 0xfe4(zero)
    mtc0 t0, COP0_DMA_SPADDR
    mtc0 t2, COP0_DMA_RAMADDR
    addiu t1, t1, -1
    mtc0 t1, COP0_DMA_WRITE
output_ready:
    mfc0 t9, COP0_DMA_BUSY
    nop
    bnez t9, output_ready
    nop
    break
    nop
