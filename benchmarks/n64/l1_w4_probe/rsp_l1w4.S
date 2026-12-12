#include <rsp.inc>
#include "obj/options.inc"
.set noreorder
.set noat
.text
.globl _start

/* R1 512 x 512, W4 plus Q0.15 per 8x64. DMA banks are word-aligned,
 * with eight bytes of slack after each 1032 byte record.
 * [000,620) folded ACT and eight bias words
 * [620,a28) ping [a30,e38) pong [e40,ec0) planar i32 row stripe
 * [ec0,ee0) discard first store, [ee0,ef0) optional guard,
 * [f00,f20) command, published count at f10, guard resume flag at f18.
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
    ori   t7, zero, 0x4000
    mtc2  t7, $v20.e1
    ori   t7, zero, 0x0400
    mtc2  t7, $v20.e2
    nop
    nop
    vor   $v29, $v30, $v20.e1
    nop
    vor   $v31, $v30, $v20.e2
#if W4_RSP_GUARD
    lw    t7, 0xf18(zero)
    ori   t8, zero, 0xee0
    beqz  t7, .Lfresh
    nop
    lqv   $v30, 0, 0, t8
.Lfresh:
#endif
    waitdma
.Lstripe:
#if W4_RSP_GUARD
    vxor  $v25, $v25, $v25
#define STRIPE_ZERO $v25
#else
#define STRIPE_ZERO $v30
#endif
    ori   s5, zero, 0x620
    in s5, s1, 1031
    addiu s1, s1, 1032
    move  t1, zero
    ori   t3, zero, 0x600
#if W4_RSP_REFINE
    /* g=8 or g=2, set explicitly for every command including replay. */
    lw    s7, 0xf1c(zero)
#else
    ori   s7, zero, 8
#endif
    ori   t8, zero, 0xe40
    sqv   STRIPE_ZERO, 0, 0, t8
    sqv   STRIPE_ZERO, 0, 16, t8
    sqv   STRIPE_ZERO, 0, 32, t8
    sqv   STRIPE_ZERO, 0, 48, t8
    sqv   STRIPE_ZERO, 0, 64, t8
    sqv   STRIPE_ZERO, 0, 80, t8
    sqv   STRIPE_ZERO, 0, 96, t8
    sqv   STRIPE_ZERO, 0, 112, t8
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
#if W4_RSP_GUARD
    luv   $v12, 0, 0, t5
#endif
    move  t2, t4
    move  t9, zero
    ori   a0, zero, 0xec0
#if W4_RSP_GUARD
    nop
    vxor  $v30, $v30, $v12
    nop
#endif
    luv   $v12, 0, 0, t4
    luv   $v13, 0, 8, t4
    luv   $v14, 0, 16, t4
    luv   $v15, 0, 24, t4
    vmudh $v25, $v29, $v21.e0
    vmadh $v25, $v31, $v21.e1
    vand  $v16, $v12, $v20.e0
    bnez  s6, .Lfold
    vand  $v17, $v13, $v20.e0
.balign 8
.Lexact:
    /* B = lo + 16*hi. V = 128*B, H = hi*2048.
     * V*x + H*(floor(y/16)-x) + H*((y&15)<<12)/65536
     * gives 128*(lo*x+hi*y) in ACC[47:16]. All VMADM terms
     * are multiples of 65536 before shifting. ACC_LO may be
     * clobbered by VAND without affecting the next carry.
     * Seed this sum with -1024*sum(x,y) split into 14+10 bit shifts.
     * Multiply the signed result by S using VMUDL + VMADM.
     */
#include "obj/exact.inc"
    j     .Lend
    nop
.balign 8
.Lfold:
#include "obj/fast.inc"
    nop
    nop
.Lend:
    nop
    sqv   $v27, 0, 0, a0
    bnez  s7, .Lgroup
    sqv   $v28, 0, 16, a0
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
#if W4_RSP_GUARD
    ori   t7, zero, 0xee0
    sqv   $v30, 0, 0, t7
#endif
    break
    nop

.data
.balign 8
.word 0, 0
