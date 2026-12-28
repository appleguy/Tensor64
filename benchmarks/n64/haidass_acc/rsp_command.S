/* Both images use this exact controller. No RSPQ state below 0x220 is touched. */
#include <rsp.inc>
.set noreorder
.set noat
.text
.balign 8
.globl hac_entry
.macro dma_wait
1:
    mfc0 t0, $4
    andi t0, t0, 12
    bnez t0, 1b
    nop
.endm
.macro dma_read dst, src, minus
    mtc0 \dst, $0
    mtc0 \src, $1
    ori t0, zero, \minus
    mtc0 t0, $2
.endm
hac_entry:
    lw s0, 0xfd8(zero)   /* K-major codes, then scales */
    lw s1, 0xfdc(zero)   /* row 0 activation */
    lw s2, 0xfe0(zero)   /* row 0 sum array */
    lw s3, 0xfe4(zero)   /* row 0 output */
    ori t1, zero, 0xe20
    move t2, s2
    ori t3, zero, 4
sum_loop:
    dma_read t1,t2,31
    dma_wait
    addiu t1,t1,104
    addiu t3,t3,-1
    bnez t3,sum_loop
    addiu t2,t2,26880
    move s4, zero
strip:
    vxor $v00, $v00, $v00
    ori t2,zero,32
    ori t1,zero,0xc20
    sll s7,s4,10
    addu s7,s0,s7
clear:
    sqv $v00, 0, 0, t1
    addiu t2,t2,-1
    bnez t2,clear
    addiu t1,t1,16
    ori s6,zero,0x220
    move t1,s6
    move t2,s7
    ori t3,zero,8
start_bank:
    dma_read t1,t2,127
    dma_wait
    addiu t1,t1,128
    addiu t3,t3,-1
    bnez t3,start_bank
    addiu t2,t2,128
    move s5,zero
group:
    dma_wait
    ori t1,zero,0xa20
    sll t2,s5,7
    addu t2,t2,s1
    ori t3,zero,4
act_loop:
    dma_read t1,t2,127
    dma_wait
    addiu t1,t1,128
    addiu t3,t3,-1
    bnez t3,act_loop
    addiu t2,t2,26880
    sll t1,s5,4
    sll t2,s4,3
    addu t2,t2,t1
    addiu t2,t2,16384
    addu t2,t2,s0
    ori t1,zero,0xfd0
    dma_read t1,t2,7
    dma_wait
    sll t1,s5,2
    addiu t1,t1,0xe20
    sw t1,0xff4(zero)
    sw s6,0xff0(zero)
    addiu t3,s5,-7
    beqz t3,execute_group
    xori t1,s6,0x400
    addiu t2,s7,2048
    dma_read t1,t2,1023
execute_group:
    jal hac_inner
    nop
    addiu s5,s5,1
    xori s6,s6,0x400
    addiu t0,s5,-8
    bnez t0,group
    addiu s7,s7,2048
    dma_wait
    ori t1,zero,0xc20
    sll t2,s4,7
    addu t2,t2,s3
    ori t3,zero,4
drain:
    mtc0 t1,$0
    mtc0 t2,$1
    ori t0,zero,127
    mtc0 t0,$3
    dma_wait
    addiu t1,t1,128
    addiu t3,t3,-1
    bnez t3,drain
    addiu t2,t2,26880
    addiu s4,s4,1
    addiu t0,s4,-2
    bnez t0,strip
    nop
    dma_wait
    break
    nop
.balign 8
.globl hac_inner
hac_inner:
    /* The emitter inserts the checked words, replacing BREAK with JR ra. */
/* sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.58 */
