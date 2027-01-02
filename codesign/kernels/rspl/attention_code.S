/* Raw values in score-style planar tiles, 8 features per tile. Output
 * codes are matrix_input records. Shift and reciprocal are separate words,
 * in query-major, 32-column order. */
#include <rsp.inc>
.set noreorder
.text
.balign 8
entry:
    lw s0, 0xfe0(zero)
    lw s1, 0xfe4(zero)
    lw s2, 0xfe8(zero)
    lw s3, 0xfec(zero)
    lw s4, 0xff0(zero)
    move t0, zero
    move t1, s4
size_input:
    addiu t1, t1, -1
    bnez t1, size_input
    addu t0, t0, s3
    sll s5, s4, 5
    addiu t2, t0, 127
    srl t2, t2, 7
    sll s7, t2, 8
    sll t2, t2, 4
    addu s7, s7, t2
    sll t0, t0, 2
    mtc0 zero, COP0_DMA_SPADDR
    mtc0 s0, COP0_DMA_RAMADDR
    addiu t0, t0, -1
    mtc0 t0, COP0_DMA_READ
    addiu gp, zero, 0x800
    addiu fp, zero, 0xb00
    move s6, zero
    vxor $v00, $v00, $v00
    move t0, gp
    addu t1, gp, s7
clear_output:
    sqv $v00, 0, 0, t0
    addiu t0, t0, 16
    bne t0, t1, clear_output
    nop
    bgezal zero, wait_dma
    nop
query:
    move sp, s6
    srl k1, s3, 5
code_group:
    addiu t0, zero, 0xc00
    move t1, sp
    addiu t2, zero, 4
code_tiles:
    addiu t3, t1, 16
code_lanes:
    lhu t4, 0(t1)
    lhu t5, 16(t1)
    sll t4, t4, 16
    or t4, t4, t5
    sw t4, 0(t0)
    addiu t1, t1, 2
    bne t1, t3, code_lanes
    addiu t0, t0, 4
    addiu t2, t2, -1
    addu t1, t1, s5
    bnez t2, code_tiles
    addiu t1, t1, -16
    move sp, t1
    addiu a0, zero, 0xc00
    move a1, gp
    addiu a2, zero, 32
    bgezal zero, fixed_q12
    move a3, fp
    addiu gp, gp, 64
    srl t1, fp, 3
    andi t1, t1, 3
    addiu t1, t1, -3
    bnez t1, advance_group
    addiu fp, fp, 8
    addiu gp, gp, 16
advance_group:
    addiu k1, k1, -1
    bnez k1, code_group
    nop
    addiu s4, s4, -1
    bnez s4, query
    addiu s6, s6, 32

    addiu t0, zero, 0x800
    mtc0 t0, COP0_DMA_SPADDR
    mtc0 s1, COP0_DMA_RAMADDR
    addiu s7, s7, -1
    mtc0 s7, COP0_DMA_WRITE
    addiu t0, zero, 0xb00
    subu t1, fp, t0
    mtc0 t0, COP0_DMA_SPADDR
    mtc0 s2, COP0_DMA_RAMADDR
    addiu t1, t1, -1
    mtc0 t1, COP0_DMA_WRITE
    bgezal zero, wait_dma
    nop
    break
    nop

wait_dma:
    mfc0 t9, COP0_DMA_BUSY
    nop
    bnez t9, wait_dma
    nop
    jr ra
    nop
