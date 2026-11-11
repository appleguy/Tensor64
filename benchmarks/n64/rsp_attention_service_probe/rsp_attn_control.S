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
 addiu s1,-1
 bnez s1,.Lloop
 nop
 break
 nop
#include <rsp_dma.inc>
.data
.align 3
.word 0,0
