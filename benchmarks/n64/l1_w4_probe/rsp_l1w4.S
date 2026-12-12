#include <rsp.inc>
.set noreorder
.set noat
.text
.globl _start

/* R1 512 x 512, W4 plus Q0.15 per 8x64. DMA banks are word-aligned,
 * with eight bytes of slack after each 1032 byte record.
 * [000,620) folded ACT and eight bias words
 * [620,a28) ping [a30,e38) pong [e40,ec0) planar i32 row stripe
 * [f00,f18) command, byte 0xf10 is the published stripe count (word).
 */
.macro waitdma
1:
    mfc0  t0, $4
    andi  t0, t0, 0x0c
    bnez  t0, 1b
    nop
.endm
.macro in dst, src, len
    mtc0  \dst, $0
    mtc0  \src, $1
    ori   t0, zero, \len
    mtc0  t0, $2
.endm

_start:
    lw    s0, 0xf00(zero)
    lw    s1, 0xf04(zero)
    lw    s2, 0xf08(zero)
    lw    s3, 0xf0c(zero)
    lw    s6, 0xf14(zero)
    move  s4, zero
    in zero, s0, 1567
    ori   t7, zero, 0x7800
    mtc2  t7, $v20.e0
    ctc2  zero, COP2_CTRL_VCO
    vxor  $v30, $v30, $v30
    waitdma
.Lstripe:
    ori   s5, zero, 0x620
    in s5, s1, 1031
    addiu s1, s1, 1032
    move  t1, zero
    ori   t3, zero, 0x600
    ori   s7, zero, 8
    ori   t8, zero, 0xe40
    sqv   $v30, 0, 0, t8
    sqv   $v30, 0, 16, t8
    sqv   $v30, 0, 32, t8
    sqv   $v30, 0, 48, t8
    sqv   $v30, 0, 64, t8
    sqv   $v30, 0, 80, t8
    sqv   $v30, 0, 96, t8
    sqv   $v30, 0, 112, t8
.Lgroup:
    lqv   $v00, 0, 0, t1
    lqv   $v01, 0, 16, t1
    lqv   $v02, 0, 32, t1
    lqv   $v03, 0, 48, t1
    lqv   $v04, 0, 64, t1
    lqv   $v05, 0, 80, t1
    lqv   $v06, 0, 96, t1
    lqv   $v07, 0, 112, t1
    lqv   $v08, 0, 128, t1
    lqv   $v09, 0, 144, t1
    lqv   $v10, 0, 160, t1
    lqv   $v11, 0, 176, t1
    llv   $v21, 0, 0, t3
    addiu t1, t1, 192
    addiu t3, t3, 4
    move  t4, s5
    addiu t5, s5, 1024
    ori   t8, zero, 0xe40
    ori   t6, zero, 4
    xori  s5, s5, 0xc10
    addiu s7, s7, -1
    waitdma
    beqz  s7, .Ltile
    nop
    in s5, s1, 1031
    addiu s1, s1, 1032
.Ltile:
    bnez  s6, .Lfold
    nop
    /* Pair bytes B = lo + 16*hi, V = B*128 and H = hi*2048.
     * V*x + H*(floor(y/16)-x) + H*((y&15)<<12)/65536
     * equals (lo*x+hi*y)*128 in ACC[47:16] modulo 2^32.
     * Every VMADM product has low 16 bits zero, so the VAND
     * writes to ACC[15:0] carry no information into the dot.
     */
#include "obj/exact.inc"
    j .Lepilogue
    nop
.Lfold:
    /* The same formula with the odd x rounded to 16 and no remainder. */
#include "obj/fast.inc"
.Lepilogue:
    vsar  $v25, COP2_ACC_MD
    vsar  $v26, COP2_ACC_HI
    lqv   $v23, 0, 0, t8
    lqv   $v24, 0, 16, t8
    addiu t5, t5, 2
    addiu t4, t4, 256
    /* Subtract (8*128)*sum(x), yielding signed D*128. */
    vsubc $v25, $v25, $v21.e1
    vsub  $v26, $v26, $v21.e0
    addiu t8, t8, 32
    addiu t6, t6, -1
    nop
    /* floor((lo16 * S)/65536) + signed_hi16 * S, with S = scale << exponent. */
    vmudl $v31, $v25, $v22.e0
    vmadm $v31, $v26, $v22.e0
    vsar  $v27, COP2_ACC_LO
    vsar  $v28, COP2_ACC_MD
    nop
    nop
    nop
    vaddc $v27, $v27, $v23
    vadd  $v28, $v28, $v24
    nop
    nop
    nop
    sqv   $v27, 0, -32, t8
    bnez  t6, .Ltile
    sqv   $v28, 0, -16, t8
    bnez  s7, .Lgroup
    nop
    ori   t7, zero, 0xe40
    mtc0  t7, $0
    mtc0  s2, $1
    ori   t0, zero, 127
    mtc0  t0, $3
    waitdma
    addiu s2, s2, 128
    addiu s4, s4, 1
    sw    s4, 0xf10(zero)
    bne   s4, s3, .Lstripe
    nop
    break
    nop

.data
.balign 8
.word 0, 0
