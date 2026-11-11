#include <rsp.inc>
#define KA 0x000
#define KO 0x200
.set noreorder
.set at
.text
.globl _start
_start:
 lw s1,0xf00(zero)
 lw s2,0xf04(zero)
.Lloop:
 li t0,KA
 lqv $v16,0,0,t0
 lqv $v17,0,16,t0
 lqv $v18,0,32,t0
 lqv $v19,0,48,t0
 lqv $v20,0,64,t0
 lqv $v21,0,80,t0
 lqv $v22,0,96,t0
 lqv $v23,0,112,t0
 addiu s1,-1
 bnez s1,.Lloop
 nop
 li t0,0x400
 sqv $v16,0,0,t0
 sqv $v17,0,16,t0
 sqv $v18,0,32,t0
 sqv $v19,0,48,t0
 sqv $v20,0,64,t0
 sqv $v21,0,80,t0
 sqv $v22,0,96,t0
 sqv $v23,0,112,t0
 break
 nop
#include <rsp_dma.inc>
.data
.align 3
.word 0,0
