/* The driver handles padded groups of 128 raw gate/up sums. */
#include <rsp.inc>
.set noreorder
.text
.balign 8
entry:
    vxor $v00, $v00, $v00
    ctc2 zero, $0
    ori t0, zero, 0x8000
    addiu t1, zero, 1
    mtc2 t0, $v28.e0
    mtc2 t1, $v27.e0
    vor $v28, $v00, $v28.e0
    lw s0, 0xfe0(zero)
    lw s1, 0xfe4(zero)
    lw s2, 0xfe8(zero)
    lw s3, 0xfec(zero)
    lw s4, 0xff0(zero)
    lw s5, 0xff4(zero)
    addiu s6, zero, 0x410
    addiu s7, zero, 0xd20
    beqz s3, done
    move t0, s6
    bgezal zero, read_group
    addiu s4, s4, 15

group:
    mfc0 t9, COP0_DMA_BUSY
    nop
    bnez t9, group
    nop
    addiu s3, s3, -1
    beqz s3, begin_math
    xori t0, s6, 0xc00
    bgezal zero, read_group
    nop
begin_math:
    move t0, s6
    addiu t1, s6, 512
    move a0, zero
    move t6, zero
fold:
    lw t3, 0(t0)
    lw t4, 512(t0)
    addiu t0, t0, 4
    sra t5, t3, 31
    sra t7, t4, 31
    xor t3, t3, t5
    xor t4, t4, t7
    or a0, a0, t3
    bne t0, t1, fold
    or t6, t6, t4
    bgezal zero, fixed_shift
    addiu a1, zero, 14
    move gp, v0
    bgezal zero, fixed_shift
    move a0, t6
    move fp, v0
    move sp, s6

vector:
    move t0, sp
    move t2, s7
    addiu a0, s7, 16
gather:
    lw t1, 0(t0)
    lw t3, 512(t0)
    sllv t4, t1, gp
    sllv t3, t3, fp
    sra t4, t4, 16
    sra t3, t3, 16
    sh t4, 0(t2)
    sh t3, 16(t2)
    bltz s4, gate_right
    subu t9, zero, s4
    sllv t8, t1, s4
    sra t9, t8, s4
    beq t9, t1, gate_clamp
    nop
    /* A left shift overflowed. Its original sign selects the endpoint. */
    b gate_clamp
    lui t8, 8
gate_right:
    sra t8, t1, t9
gate_clamp:
    lui t9, 8
    slt t7, t8, t9
    bnez t7, clamp_low
    nop
    bltz t1, lut_zero
    ori t4, zero, 0x8000
    move t5, t4
    b gather_store
    move t6, zero
clamp_low:
    subu t7, zero, t9
    slt t7, t7, t8
    beqz t7, lut_zero
    addu t8, t8, t9
    srl t7, t8, 11
    sll t7, t7, 1
    lhu t4, 0(t7)
    lhu t5, 2(t7)
    andi t6, t8, 2047
    b gather_store
    sll t6, t6, 5
lut_zero:
    move t4, zero
    move t5, zero
    move t6, zero
gather_store:
    sh t4, 32(t2)
    sh t5, 48(t2)
    sh t6, 64(t2)
    addiu t2, t2, 2
    bne t2, a0, gather
    addiu t0, t0, 4
    bgezal zero, activation_products
    move t0, s7

    move t0, s7
    move t1, sp
    addiu t2, s7, 16
interleave:
    lhu t3, 0(t0)
    lhu t4, 16(t0)
    sll t3, t3, 16
    or t3, t3, t4
    sw t3, 0(t1)
    addiu t0, t0, 2
    bne t0, t2, interleave
    addiu t1, t1, 4
    addiu sp, sp, 32
    addiu t0, s6, 512
    bne sp, t0, vector
    nop

    move a0, s6
    addiu a1, zero, 0xc10
    addiu a2, zero, 128
    bgezal zero, fixed_q12
    addiu a3, zero, 0xd10
    /* alpha = 2^power / reciprocal. The host encodes the one scale for all four lanes of alpha. */
    lw t0, 0xd10(zero)
    addu t1, s4, s5
    addiu t1, t1, 48
    subu t1, t1, gp
    subu t1, t1, fp
    subu t1, t1, t0
    sw t1, 0xd10(zero)
    sw zero, 0xd18(zero)
    sw zero, 0xd1c(zero)
    addiu t0, zero, 0xc10
write_ready:
    mfc0 t9, COP0_DMA_BUSY
    nop
    bnez t9, write_ready
    nop
    mtc0 t0, COP0_DMA_SPADDR
    mtc0 s2, COP0_DMA_RAMADDR
    addiu t9, zero, 271
    mtc0 t9, COP0_DMA_WRITE
    xori s6, s6, 0xc00
    bnez s3, group
    addiu s2, s2, 272
finish:
    mfc0 t9, COP0_DMA_BUSY
    nop
    bnez t9, finish
    nop
done:
    break
    nop

read_group:
    mtc0 t0, COP0_DMA_SPADDR
    mtc0 s0, COP0_DMA_RAMADDR
    addiu t9, zero, 511
    mtc0 t9, COP0_DMA_READ
    addiu t0, t0, 512
    mtc0 t0, COP0_DMA_SPADDR
    mtc0 s1, COP0_DMA_RAMADDR
    addiu s0, s0, 512
    mtc0 t9, COP0_DMA_READ
    jr ra
    addiu s1, s1, 512
