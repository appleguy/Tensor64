#include <rsp.inc>
#include "abi.h"
.set noreorder
.set noat

/* CPU owns SP setup while halted, then relinquishes the DMA channel.
 * The RSP fetches an immutable descriptor, validates it, loads a fixed page,
 * and returns to permanent code. Pages use unsigned wraparound arithmetic.
 * Padding varies transfer size; it is not claimed as useful optimized code.
 */
.section .resident,"ax",@progbits
.globl _start, page_return
_start:
    sw zero, PG_STATUS(zero)
1:  mfc0 t0, COP0_SP_STATUS
    andi t0, t0, SP_STATUS_DMA_BUSY | SP_STATUS_DMA_FULL
    bnez t0, 1b
    nop
    lw s0, PG_BLOB_BASE(zero)
    lw s1, PG_TABLE_BASE(zero)
    lw s2, PG_PAGE_INDEX(zero)
    lw s4, PG_BLOB_BYTES(zero)
    li v0, 2                         /* invalid command */
    andi t0, s0, 7
    bnez t0, page_error
    nop
    andi t0, s1, 7
    bnez t0, page_error
    nop
    sltiu t0, s2, PG_PAGE_COUNT
    beqz t0, page_error
    nop
    /* CPU supplies physical RDRAM addresses; reject aliases/overflow. */
    li t1, 0x00800000
    sltu t0, s0, t1
    beqz t0, page_error
    nop
    addiu t1, t1, -(PG_PAGE_COUNT * 16)
    sltu t0, t1, s1
    bnez t0, page_error
    nop
    sll t0, s2, 4
    addu s1, s1, t0
    li t0, PG_DESCRIPTOR
    mtc0 t0, COP0_DMA_SPADDR
    mtc0 s1, COP0_DMA_RAMADDR
    li t0, 15
    mtc0 t0, COP0_DMA_READ
2:  mfc0 t0, COP0_SP_STATUS
    andi t0, t0, SP_STATUS_DMA_BUSY | SP_STATUS_DMA_FULL
    bnez t0, 2b
    nop
    lw t0, PG_DESCRIPTOR(zero)        /* relative blob offset */
    lhu s3, PG_DESCRIPTOR+4(zero)      /* SP target with IMEM bit */
    lhu a1, PG_DESCRIPTOR+6(zero)      /* padded bytes minus one */
    lhu s5, PG_DESCRIPTOR+8(zero)      /* entry low PC bits */
    lhu t1, PG_DESCRIPTOR+10(zero)     /* ABI version */
    lw s7, PG_DESCRIPTOR+12(zero)      /* immutable page ID */
    li v0, 3                         /* invalid descriptor */
    li t2, PG_ABI_VERSION
    bne t1, t2, page_error
    nop
    li t2, PG_WINDOW_SP
    bne s3, t2, page_error
    nop
    li t2, PG_WINDOW_OFFSET
    bne s5, t2, page_error
    nop
    addiu t2, s2, 1
    bne s7, t2, page_error
    nop
    andi t2, t0, 7
    bnez t2, page_error
    nop
    andi t2, a1, 7
    li t3, 7
    bne t2, t3, page_error
    nop
    sltiu t2, a1, PG_WINDOW_SIZE
    beqz t2, page_error
    nop
    addiu t3, a1, 1
    addu t3, t0, t3                  /* source offset plus size */
    sltu t2, t3, t0
    bnez t2, page_error
    nop
    sltu t2, s4, t3
    bnez t2, page_error
    nop
    addu t3, s0, t3
    sltu t2, t3, s0
    bnez t2, page_error
    nop
    li t2, 0x00800000
    sltu t2, t2, t3
    bnez t2, page_error
    nop
    addu a0, s0, t0
    mtc0 s3, COP0_DMA_SPADDR
    mtc0 a0, COP0_DMA_RAMADDR
    /* Adjacent reads bracket issue-to-first-entry with polling/jump overhead.
     * Descriptor DMA is complete before this clock snapshot. */
    mfc0 s6, COP0_DP_CLOCK
    mtc0 a1, COP0_DMA_READ
3:  mfc0 t0, COP0_SP_STATUS
    andi t0, t0, SP_STATUS_DMA_BUSY | SP_STATUS_DMA_FULL
    bnez t0, 3b
    nop
    jr s5
    nop
page_return:
    li t0, 1
    sw t0, PG_STATUS(zero)
    break
    nop
page_error:
    sw v0, PG_STATUS(zero)
    break
    nop
    .balign 8
#ifdef BAD_RESIDENT
    .space PG_WINDOW_OFFSET
#endif

/* The first instruction in every page snapshots entry before doing work. */
.macro page_enter ident
    mfc0 t9, COP0_DP_CLOCK
    subu t8, t9, s6
    li t7, 0x00ffffff
    and t8, t8, t7
    sw s6, PG_ISSUE_CLOCK(zero)
    sw t9, PG_ENTRY_CLOCK(zero)
    sw t8, PG_LOAD_TICKS(zero)
    li t0, \ident
    sw t0, PG_SIGNATURE(zero)
    li t0, PG_INPUT
    li t1, PG_OUTPUT
    li t2, PG_WORDS
    lw t3, PG_KEY(zero)
    li t4, 0
    nop
.endm

.section .page_a,"ax",@progbits
.globl page_a_entry
page_a_entry:
#ifdef BAD_CROSSREF
    jal page_b_entry
    nop
#endif
    page_enter 1
.Laffine:
    lw t5, 0(t0)
    addiu t0, t0, 4
    addiu t2, t2, -1
    sll t6, t5, 1
    addu t6, t6, t5
    addu t6, t6, t3
    addu t6, t6, t4
    sw t6, 0(t1)
    addiu t4, t4, 1
    bnez t2, .Laffine
    addiu t1, t1, 4
    j page_return
    nop
    .balign 8
    .space 1024 - (. - page_a_entry)

.section .page_b,"ax",@progbits
.globl page_b_entry
page_b_entry:
    page_enter 2
    move t4, t3
.Lrotate:
    lw t5, 0(t0)
    addiu t0, t0, 4
    addiu t2, t2, -1
    xor t6, t5, t3
    sll t7, t6, 5
    srl t6, t6, 27
    or t6, t6, t7
    addu t6, t6, t4
    move t4, t5
    sw t6, 0(t1)
    bnez t2, .Lrotate
    addiu t1, t1, 4
    j page_return
    nop
    .balign 8
    .space 2048 - (. - page_b_entry)

.section .page_c,"ax",@progbits
.globl page_c_entry
page_c_entry:
    page_enter 3
    move t7, t3
.Lprefix:
    lw t5, 0(t0)
    addiu t0, t0, 4
    addiu t2, t2, -1
    addu t7, t7, t5
    addu t6, t3, t4
    xor t6, t6, t7
    sw t6, 0(t1)
    addiu t4, t4, 1
    bnez t2, .Lprefix
    addiu t1, t1, 4
    j page_return
    nop
    .balign 8
    .space 3072 - (. - page_c_entry)
