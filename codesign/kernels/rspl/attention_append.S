/* K/V sums at 0 and 0x100, resident A/B at 0x200/0x280; 0x400 is
 * a pair of value scales and 0x500 is one [keys, key scales] tile. */
#include <rsp.inc>
.set noreorder
.text
.balign 8
entry:
    lw s0, 0xfdc(zero)
    lw s1, 0xfd4(zero)
    sll s2, s0, 4
    addiu s2, s2, 32
    lw s3, 0xfc8(zero)
    lw s4, 0xfcc(zero)
    lw s5, 0xfd0(zero)
    srl t0, s1, 3
    beqz t0, key_address
    andi gp, s1, 7
key_offset:
    addiu t0, t0, -1
    bnez t0, key_offset
    addu s3, s3, s2
key_address:
    sll t0, s1, 4
    addu s4, s4, t0
    sll t0, s1, 2
    andi t0, t0, 0xfff8
    addu s5, s5, t0
    sll s6, s0, 2
    sll s7, s0, 1
    lw t0, 0xfc0(zero)
    lw t1, 0xfc4(zero)
    addiu t2, s6, -1
    addiu t3, zero, 0x100
    mtc0 zero, COP0_DMA_SPADDR
    mtc0 t0, COP0_DMA_RAMADDR
    mtc0 t2, COP0_DMA_READ
    mtc0 t3, COP0_DMA_SPADDR
    mtc0 t1, COP0_DMA_RAMADDR
    mtc0 t2, COP0_DMA_READ
    bgezal zero, wait_dma
    nop
    addiu t0, zero, 0x500
    addiu t1, s2, -1
    mtc0 t0, COP0_DMA_SPADDR
    mtc0 s3, COP0_DMA_RAMADDR
    mtc0 t1, COP0_DMA_READ
    addiu t0, zero, 0x400
    addiu t1, zero, 7
    mtc0 t0, COP0_DMA_SPADDR
    mtc0 s5, COP0_DMA_RAMADDR
    mtc0 t1, COP0_DMA_READ

    move a0, zero
    bgezal zero, normalize_block
    addiu a1, zero, 14
    move fp, v0
    move t0, zero
    addiu t1, zero, 0x200
    addiu t2, zero, 0x280
    bgezal zero, attention_rotate
    move t3, s7
    bgezal zero, cache_codes
    move a0, zero
    lw a1, 0xfe8(zero)
    lw a2, 0xfe0(zero)
    addiu a2, a2, 16
    bgezal zero, cache_scale
    subu a2, a2, fp
    move fp, v0
    bgezal zero, wait_dma
    nop
    sll t0, gp, 1
    addiu t0, t0, 0x500
    move t1, zero
scatter_key:
    lh t2, 0(t1)
    addiu t1, t1, 2
    sh t2, 0(t0)
    bne t1, s7, scatter_key
    addiu t0, t0, 16
    sll t0, gp, 2
    addu t0, t0, s2
    sw fp, 0x4e0(t0)
    addiu t0, zero, 0x500
    addiu t1, s2, -1
    mtc0 t0, COP0_DMA_SPADDR
    mtc0 s3, COP0_DMA_RAMADDR
    mtc0 t1, COP0_DMA_WRITE

    addiu a0, zero, 0x100
    bgezal zero, normalize_block
    addiu a1, zero, 14
    move fp, v0
    bgezal zero, cache_codes
    addiu a0, zero, 0x100
    addiu a1, zero, 16513
    lw a2, 0xfe4(zero)
    addiu a2, a2, 19
    bgezal zero, cache_scale
    subu a2, a2, fp
    andi t0, s1, 1
    sll t0, t0, 2
    sw v0, 0x400(t0)
    lw t0, 0xfd8(zero)
    addiu t1, zero, 0x100
    sll t0, t0, 4
    addiu t0, t0, -16
    sll t0, t0, 20
    srl t2, s0, 3
    addiu t2, t2, -1
    sll t2, t2, 12
    or t0, t0, t2
    ori t0, t0, 15
    mtc0 t1, COP0_DMA_SPADDR
    mtc0 s4, COP0_DMA_RAMADDR
    mtc0 t0, COP0_DMA_WRITE
    addiu t0, zero, 0x400
    addiu t1, zero, 7
    mtc0 t0, COP0_DMA_SPADDR
    mtc0 s5, COP0_DMA_RAMADDR
    mtc0 t1, COP0_DMA_WRITE
    bgezal zero, wait_dma
    nop
    break
    nop

/* a0 = aligned int16 array. Reciprocal and rounding match att_codes(wide=1).
 * Return max magnitude in a0. */
cache_codes:
    move k0, ra
    move t0, a0
    addu t1, a0, s7
    move t2, zero
cache_peak:
    lh t3, 0(t0)
    addiu t0, t0, 2
    sra t4, t3, 31
    xor t3, t3, t4
    subu t3, t3, t4
    sltu t4, t2, t3
    beqz t4, peak_more
    sltiu t4, t3, 32767
    addiu t2, zero, 32767
    beqz t4, peak_more
    nop
    move t2, t3
peak_more:
    bne t0, t1, cache_peak
    nop
    move a0, t2
    bgezal zero, fixed_recip
    lui a1, 0x07f0
    subu t0, t1, s7
    ctc2 zero, $0
    mtc2 v0, $v02.e0
cache_quantize:
    lqv $v01, 0, 0, t0
    addiu t0, t0, 16
    vmulf $v01, $v01, $v02.e0
    vadd $v01, $v01, $v01
    vadd $v01, $v01, $v01
    vadd $v01, $v01, $v01
    bne t0, t1, cache_quantize
    sqv $v01, 0, -16, t0
    jr k0
    nop

/* a0 = peak, a1 = positive mantissa, a2 = signed shift. Result v0.
 * The supported head widths keep the unshifted product under INT32_MAX. */
cache_scale:
    move v0, zero
multiply_scale:
    andi t0, a1, 1
    beqz t0, scale_next
    srl a1, a1, 1
    addu v0, v0, a0
scale_next:
    bnez a1, multiply_scale
    sll a0, a0, 1
    bltz a2, scale_right
    slti t0, a2, 32
    beqz t0, scale_rail
    nop
    sllv t0, v0, a2
    srav t1, t0, a2
    bne t1, v0, scale_rail
    nop
    jr ra
    move v0, t0
scale_right:
    subu t0, zero, a2
    slti t1, t0, 32
    bnez t1, scale_done
    srlv v0, v0, t0
    move v0, zero
scale_done:
    jr ra
    nop
scale_rail:
    lui v0, 0x7fff
    jr ra
    ori v0, v0, 0xffff

wait_dma:
    mfc0 t9, COP0_DMA_BUSY
    nop
    bnez t9, wait_dma
    nop
    jr ra
    nop
