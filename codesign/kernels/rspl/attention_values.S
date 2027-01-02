/* At most 128 padded positions, one feature tile = 8 features. The first
 * 48 positions ping-pong at 0 and 0x300. Any tail goes in 0x600–0xaff.
 * All four weight arrays at 0xb00–0xeff, output tile at 0xf00–0xf7f. */
#include <rsp.inc>
.set noreorder
.text
.balign 8
entry:
    vxor $v00, $v00, $v00
    lw s0, 0xfe0(zero)
    lw t0, 0xfe4(zero)
    lw s1, 0xfe8(zero)
    lw t1, 0xfec(zero)
    lw s2, 0xff0(zero)
    lw s3, 0xff4(zero)
    lw s6, 0xff8(zero)
    sll s4, t1, 1
    sll gp, t1, 4
    sll s6, s6, 4
    addiu fp, zero, 768
    sltiu t3, gp, 768
    beqz t3, chunk_size
    sll t2, s2, 5
    move fp, gp
chunk_size:
    srl t9, t2, 5
    move t1, zero
size_weights:
    addiu t9, t9, -1
    bnez t9, size_weights
    addu t1, t1, s4
    addiu t2, zero, 0xb00
    mtc0 t2, COP0_DMA_SPADDR
    mtc0 t0, COP0_DMA_RAMADDR
    addiu t1, t1, -1
    mtc0 t1, COP0_DMA_READ
    move s5, zero
    move t0, s5
    bgezal zero, read_head
    move t1, s0
    bgezal zero, wait_dma
    nop
    bgezal zero, read_tail
    nop

feature_tile:
    bgezal zero, wait_dma
    addiu s3, s3, -1
    beqz s3, dot_queries
    xori t0, s5, 0x300
    bgezal zero, read_head
    addu t1, s0, s6
dot_queries:
    addiu a0, zero, 0xb00
    move a1, s2
    addiu a2, zero, 0xf00
dot_query:
    move t0, a0
    move t1, s5
    addu t2, a0, s4
    srl t3, fp, 3
    addu t3, t3, a0
    addiu t3, t3, -16
    addiu t4, zero, 0x600
    bgezal zero, attention_values
    move t5, a2
    addu a0, a0, s4
    addiu a1, a1, -1
    bnez a1, dot_query
    addiu a2, a2, 32
    bgezal zero, wait_dma
    nop
    addiu t0, zero, 0xf00
    subu t1, a2, t0
    mtc0 t0, COP0_DMA_SPADDR
    mtc0 s1, COP0_DMA_RAMADDR
    addiu t1, t1, -1
    mtc0 t1, COP0_DMA_WRITE
    addu s0, s0, s6
    addu s1, s1, t1
    addiu s1, s1, 1
    beqz s3, finish
    xori s5, s5, 0x300
    bgezal zero, read_tail
    nop
    b feature_tile
    nop
finish:
    bgezal zero, wait_dma
    nop
    break
    nop

read_head:
    mtc0 t0, COP0_DMA_SPADDR
    mtc0 t1, COP0_DMA_RAMADDR
    addiu t9, fp, -1
    mtc0 t9, COP0_DMA_READ
    jr ra
    nop

read_tail:
    beq gp, fp, no_tail
    addiu t0, zero, 0x600
    addu t1, s0, fp
    subu t9, gp, fp
    mtc0 t0, COP0_DMA_SPADDR
    mtc0 t1, COP0_DMA_RAMADDR
    addiu t9, t9, -1
    mtc0 t9, COP0_DMA_READ
no_tail:
    jr ra
    nop

wait_dma:
    mfc0 t9, COP0_DMA_BUSY
    nop
    bnez t9, wait_dma
    nop
    jr ra
    nop
