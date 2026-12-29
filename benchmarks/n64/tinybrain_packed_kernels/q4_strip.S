/* One Q4 64-row band. The builder links the actual affine tile at the
 * end of this driver, replacing its BREAK with JR RA. t0..t7 and all
 * vector registers are private to the tile. DMEM offsets are bytes. */
#include <rsp.inc>
.set noreorder
.set noat
.text
.balign 8
.globl q4s_entry
q4s_entry:
    lw s0, 0xfc0(zero)       /* physical tile base */
    lw s1, 0xfc4(zero)       /* prepared slab base */
    lw s2, 0xfc8(zero)       /* contiguous raw returns */
    lw s6, 0xfcc(zero)       /* two or three slabs */
    ori s3, zero, 0x300      /* weight banks 300 and 780 */
    ori s4, zero, 0xc00      /* raw group */
    sll s5, s6, 3            /* remaining tiles */
    addiu a0, s6, -1         /* first group 1 or 2, then 7 full, then 1 */
    ori s7, zero, SP_WSTATUS_SET_SIG0
    ori a1, zero, 8
    sw zero, 0xfc0(zero)
    sw a1, 0xfcc(zero)
    mtc0 s3, COP0_DMA_SPADDR
    mtc0 s0, COP0_DMA_RAMADDR
    ori t9, zero, 1151
    mtc0 t9, COP0_DMA_READ
    jal q4s_idle
    nop

q4s_loop:
    andi t8, s5, 7
    bnez t8, q4s_next
    nop
    /* Prior tile has finished reading the single activation plane. */
    mtc0 zero, COP0_DMA_SPADDR
    mtc0 s1, COP0_DMA_RAMADDR
    ori t9, zero, 527
    mtc0 t9, COP0_DMA_READ
    jal q4s_idle
    addiu s1, s1, 528
q4s_next:
    addiu t8, s5, -1
    beqz t8, q4s_math
    nop
    /* Skip the 32-byte CPU trailers. Never read a speculative last tile. */
    xori t8, s3, 0x480
    mtc0 t8, COP0_DMA_SPADDR
    addiu s0, s0, 1184
    mtc0 s0, COP0_DMA_RAMADDR
    ori t9, zero, 1151
    mtc0 t9, COP0_DMA_READ
q4s_math:
    sw s3, 0xfc4(zero)
    sw s4, 0xfc8(zero)
    jal affine_entry
    nop
    jal q4s_idle
    addiu s5, s5, -1
    addiu a0, a0, -1
    addiu s4, s4, 64
    bnez a0, q4s_loop
    xori s3, s3, 0x480

    /* One raw DMA per completed group. Publish only after both queue
     * flags are clear. Each RDRAM destination is written exactly once. */
    ori t8, zero, 0xc00
    subu t9, s4, t8
    mtc0 t8, COP0_DMA_SPADDR
    mtc0 s2, COP0_DMA_RAMADDR
    addu s2, s2, t9
    addiu t9, t9, -1
    mtc0 t9, COP0_DMA_WRITE
    jal q4s_idle
    ori s4, zero, 0xc00
    beqz s5, q4s_complete
    nop
    mtc0 s7, COP0_SP_STATUS
    sll s7, s7, 2
    addiu t8, s5, -1
    bnez t8, q4s_loop
    move a0, s6
    b q4s_loop
    ori a0, zero, 1

q4s_complete:
    sw s2, 0xfd0(zero)       /* exclusive end of the last RDRAM write */
    break
    nop

q4s_idle:
    mfc0 t7, COP0_DMA_BUSY
    nop
    bnez t7, q4s_idle
    nop
    mfc0 t7, COP0_DMA_FULL
    nop
    bnez t7, q4s_idle
    nop
    jr ra
    nop
.balign 32
