/* Normalize and rotate query heads directly into the scorer's packet.
 * Raw head ping-pong slots at 0/0x100; A/B at 0x200/0x280; packet at 0x400. */
#include <rsp.inc>
.set noreorder
.text
.balign 8
entry:
    lw s0, 0xfc0(zero)
    lw s1, 0xfc4(zero)
    lw s2, 0xfc8(zero)
    lw s3, 0xfcc(zero)
    sll s6, s2, 2
    sll s7, s2, 1
    move s5, zero
    addiu gp, zero, 0x400
    move fp, gp
    move t0, s3
packet_size:
    addiu t0, t0, -1
    bnez t0, packet_size
    addu fp, fp, s7
    addu t0, gp, zero
    sll t1, s3, 2
    addu t1, t1, fp
    addiu t1, t1, 15
    andi sp, t1, 0xfff0
    vxor $v00, $v00, $v00
clear:
    sqv $v00, 0, 0, t0
    addiu t0, t0, 16
    bne t0, sp, clear
    nop
    bgezal zero, read_query
    move t0, s5
    addiu s4, zero, 0xfd0
query:
    bgezal zero, wait_dma
    addiu s3, s3, -1
    beqz s3, compute
    xori t0, s5, 0x100
    bgezal zero, read_query
    nop
compute:
    lw a1, 0(s4)
    addiu a1, a1, 31
    bgez a1, shift_nonnegative
    move a0, s5
    move a1, zero
shift_nonnegative:
    slti t0, a1, 14
    bnez t0, normalize_query
    nop
    addiu a1, zero, 14
normalize_query:
    bgezal zero, normalize_block
    nop
    lw t0, 0(s4)
    addiu t0, t0, 31
    subu t0, t0, v0
    bgez t0, up_nonnegative
    slti t1, t0, 14
    move t0, zero
up_nonnegative:
    bnez t1, write_shift
    nop
    addiu t0, zero, 14
write_shift:
    sw t0, 0(fp)
    addiu fp, fp, 4
    move t0, s5
    addiu t1, zero, 0x200
    addiu t2, zero, 0x280
    bgezal zero, attention_rotate
    addu t3, s5, s7
    move t0, s5
    addu t1, s5, s7
copy_rotated:
    lqv $v01, 0, 0, t0
    addiu t0, t0, 16
    sqv $v01, 0, 0, gp
    bne t0, t1, copy_rotated
    addiu gp, gp, 16
    addiu s4, s4, 4
    bnez s3, query
    xori s5, s5, 0x100
    addiu t0, zero, 0x400
    subu t1, sp, t0
    mtc0 t0, COP0_DMA_SPADDR
    mtc0 s1, COP0_DMA_RAMADDR
    addiu t1, t1, -1
    mtc0 t1, COP0_DMA_WRITE
    bgezal zero, wait_dma
    nop
    break
    nop

read_query:
    mtc0 t0, COP0_DMA_SPADDR
    mtc0 s0, COP0_DMA_RAMADDR
    addiu t1, s6, -1
    mtc0 t1, COP0_DMA_READ
    jr ra
    addu s0, s0, s6

wait_dma:
    mfc0 t9, COP0_DMA_BUSY
    nop
    bnez t9, wait_dma
    nop
    jr ra
    nop
