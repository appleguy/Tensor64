/* The original 544 bytes are reserved. Two 512-byte banks feed the
 * checked 8-by-16 inner. Every outstanding read targets the other bank. */
    lw s0,0xfd8(zero)
    lw s1,0xfdc(zero)
    ori s2,zero,57344
    addu s2,s2,s0
    addiu t2,s1,8192
    ori t1,zero,0xe20
    dma t1,t2,255,2
    dma_wait
    move s3,zero
strip:
    sll s4,s3,10
    addu s4,s4,s0
    sll s5,s3,3
    addu s5,s5,s2
    move s6,s1
    ori s7,zero,0xe20
    ori t1,zero,0x220
    dma t1,s4,511,2
    vxor $v00,$v00,$v00
    ori t1,zero,0xa20
    ori t2,zero,8
zero_out:
    sqv $v00,0,0,t1
    sqv $v00,0,16,t1
    sqv $v00,0,32,t1
    sqv $v00,0,48,t1
    sqv $v00,0,64,t1
    sqv $v00,0,80,t1
    sqv $v00,0,96,t1
    sqv $v00,0,112,t1
    addiu t2,t2,-1
    bnez t2,zero_out
    addiu t1,t1,128
group:
    dma_wait
    ori t1,zero,0x620
    dma t1,s6,1023,2
    sw s7,0xff4(zero)
    ori t2,zero,0x220
    sw t2,0xff0(zero)
    ori t1,zero,0xa20
    sw t1,0xff8(zero)
    ori t1,zero,0xfd0
    sw t1,0xffc(zero)
    dma_wait
    dma t1,s5,7,2
    dma_wait
    addiu t1,s4,512
    ori t3,zero,0x420
    dma t3,t1,511,2
    /* Transpose first bank while second bank arrives. */
#include "weights.inc"
    jal inner
    nop
    dma_wait
    ori t2,zero,0x420
    sw t2,0xff0(zero)
    ori t1,zero,0xc20
    sw t1,0xff8(zero)
    ori t1,zero,0xfd4
    sw t1,0xffc(zero)
    addiu s7,s7,32
    addiu t1,s7,-0xf20
    beqz t1,second
    addiu s4,s4,7168
    ori t1,zero,0x220
    dma t1,s4,511,2
second:
    /* The final redundant load in the inner is clamped to this bank. */
#include "weights.inc"
    jal inner
    nop
    addiu s5,s5,56
    addiu s6,s6,1024
    addiu t1,s7,-0xf20
    bnez t1,group
    nop

    /* Return to the ordinary planar octets. Activation is now dead. */
    ori t2,zero,0xa20
    ori t3,zero,0x620
#include "drain.inc"
    ori t1,zero,0x620
    sll t2,s3,7
    ori t3,zero,0xf40
    ori t4,zero,8
write_rows:
    lw t5,0(t3)
    addiu t3,t3,4
    addu t5,t5,t2
    dma t1,t5,127,3
    dma_wait
    addiu t4,t4,-1
    bnez t4,write_rows
    addiu t1,t1,128
    addiu s3,s3,1
    addiu t1,s3,-7
    bnez t1,strip
    nop
    break
    nop
    .balign 8
    .globl inner
inner:
#include "inner.inc"
    jr ra
    nop
    .balign 8
/* sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.116 */
