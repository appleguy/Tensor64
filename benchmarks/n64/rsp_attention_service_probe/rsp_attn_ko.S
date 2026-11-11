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
 vxor $v00,$v00,$v00
 li t0,KO
 nop
 nop
 nop
 sqv $v00,0,0,t0
 sqv $v00,0,16,t0
 sqv $v00,0,32,t0
 sqv $v00,0,48,t0
 sqv $v00,0,64,t0
 sqv $v00,0,80,t0
 sqv $v00,0,96,t0
 sqv $v00,0,112,t0
 sqv $v00,0,128,t0
 sqv $v00,0,144,t0
 sqv $v00,0,160,t0
 sqv $v00,0,176,t0
 sqv $v00,0,192,t0
 sqv $v00,0,208,t0
 sqv $v00,0,224,t0
 sqv $v00,0,240,t0
 addiu s1,-1
 bnez s1,.Lloop
 nop
 break
 nop
#include <rsp_dma.inc>
.data
.align 3
.word 0,0
