/* Read the original pitched rows and sums. Write one matrix-shared
 * [8 K groups][64 dimensions][8 positions] array and split -8*sum. */
    lw s0,0xfdc(zero)
    ori s1,zero,0x220
    ori s2,zero,0xf20
    ori s3,zero,8
sum_rows:
    lw t1,0(s2)
    addiu s2,s2,4
    addiu t1,t1,1024
    dma s1,t1,31,2
    dma_wait
    addiu s3,s3,-1
    bnez s3,sum_rows
    addiu s1,s1,32

    ori s1,zero,0x220
    ori s2,zero,0xe20
    ori s3,zero,8
bias_row:
    move t2,s2
    ori t3,zero,8
bias_group:
    lw t4,0(s1)
    addiu t3,t3,-1
    sll t4,t4,3
    subu t4,zero,t4
    sh t4,0(t2)
    sra t4,t4,16
    sh t4,16(t2)
    addiu s1,s1,4
    bnez t3,bias_group
    addiu t2,t2,32
    addiu s3,s3,-1
    bnez s3,bias_row
    addiu s2,s2,2
    ori t1,zero,0xe20
    addiu t2,s0,8192
    dma t1,t2,255,3
    dma_wait

    move s4,zero
pack_group:
    ori s1,zero,0x220
    ori s2,zero,0xf20
    ori s3,zero,8
pack_row:
    lw t1,0(s2)
    addiu s2,s2,4
    addu t1,t1,s4
    dma s1,t1,127,2
    dma_wait
    addiu s3,s3,-1
    bnez s3,pack_row
    addiu s1,s1,128
    ori t2,zero,0x220
    ori t3,zero,0x620
    /* Eight aligned 8x8 tiles. */
#include "pack.inc"
    ori t1,zero,0x620
    dma t1,s0,1023,3
    addiu s0,s0,1024
    addiu s4,s4,128
    dma_wait
    addiu t1,s4,-1024
    bnez t1,pack_group
    nop
    break
    nop
    .balign 8
/* sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.116 */
