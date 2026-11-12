#include <rsp.inc>
#include "abi.h"
.set noreorder
.set at

/* Preserve the production command's DMEM geometry. The CPU initializes the
 * constant block at 0xf30 and supplies immutable command words at 0x80.
 * There is no rspq state image, hidden register initialization or live code DMA.
 */
.equ GV_STATE, 0x220
.equ GV_CONST_DATA, 0xf30
#define CMD_ADDR(offset,cmdsize) (G3_COMMAND + (offset))(zero)

.section .resident,"ax",@progbits
.globl _start, page_return
_start:
    sw zero, G3_STATUS(zero)
    sw zero, G3_COMPUTE_TICKS(zero)
    sw zero, G3_GROUPS_SEEN(zero)
    jal DMAWaitIdle
    nop
    mfc0 t0, COP0_DP_CLOCK
    sw t0, G3_KERNEL_START(zero)
    lw a0, G3_COMMAND+0(zero)
    lw a1, G3_COMMAND+4(zero)
    lw a2, G3_COMMAND+8(zero)
    lw a3, G3_COMMAND+12(zero)
    li ra, %lo(page_return)
    li t0, G3_WINDOW_OFFSET
    jr t0
    nop
page_return:
    /* Each production Batch already drains its final output DMA. Keep the
     * resident boundary explicit so no future page can leave a pending write. */
    jal DMAWaitIdle
    nop
    mfc0 t0, COP0_DP_CLOCK
    lw t1, G3_KERNEL_START(zero)
    li t2, 0x00ffffff
    subu t3, t0, t1
    and t3, t3, t2
    sw t0, G3_KERNEL_END(zero)
    sw t3, G3_KERNEL_TICKS(zero)
    li t0, 1
    sw t0, G3_STATUS(zero)
    break
    nop
#include <rsp_dma.inc>
.balign 8

/* Generated from the pinned production paired kernel. Each page contains a
 * complete matrix command and returns only to the resident continuation. */
#include "pages.inc"
