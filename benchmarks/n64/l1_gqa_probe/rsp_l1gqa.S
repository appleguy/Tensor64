#include <rsp.inc>
.set noreorder
.set noat
.text
.globl _start

/* One K or V pair. 000..1ff Q or coefficients, 200..5ff and 600..9ff
 * ping/pong input tiles, a00..dff output, f00..f3f one or two commands.
 * QK: K[position / 8][64][8]. AV: V[d / 8][128][8] or V[128][64].
 * cmd[6] = 1..128 to compact a live prefix (paired blocked only), 0 legacy.
 * QK writes ceil(L/8) tiles per head in one skip DMA. AV fetches L*8
 * bytes from each 1024-byte tile. CPU zeros the padded coefficients.
 * Both heads finish before the next DMA can overwrite their tile.
 */
.macro waitdma
1:
    mfc0  t0, $4
    andi  t0, t0, 0x0c
    bnez  t0, 1b
    nop
.endm

_start:
    ori   a0, zero, 0xf00
.Lcommand:
    lw    s0, 0(a0)   /* two Q or two coefficient arrays */
    lw    s1, 4(a0)   /* source */
    lw    s2, 8(a0)   /* destination */
    lw    s3, 12(a0)   /* 0 QK, 1 AV */
    lw    s4, 16(a0)   /* 1 independent sweeps, 0 paired */
    lw    s5, 20(a0)   /* AV only, 1 strided */
    lw    a3, 24(a0)
    ori   t7, zero, 512
    sllv  t7, t7, s3        /* tile size */
    srl   a1, t7, 2         /* operand bytes/head */
    ori   a2, zero, 512
    srlv  a2, a2, s3        /* output bytes/head */
    sll   t0, a1, 1
    addiu t0, t0, -1
    mtc0  zero, $0
    mtc0  s0, $1
    mtc0  t0, $2
    vxor  $v28, $v28, $v28
    ori   t0, zero, 128
    mtc2  t0, $v27.e0
    move  s6, zero          /* head */
    beqz  s5, .Llinear
    addiu t6, t7, -1
    /* 128 rows of 8 bytes with 56 skipped between rows */
    lui   t6, 0x0387
    ori   t6, t6, 0xf007
    ori   t7, zero, 8
.Llinear:
    ori   t0, zero, 16
    srlv  v1, t0, s3      /* number of tiles per sweep */
    beqz  a3, .Lprepared
    move  t1, zero        /* nonzero only for short AV */
    beqz  s3, .Lshortk
    addiu t0, a3, 7
    sll   t6, a3, 3
    srl   t1, t0, 3       /* MAC groups, incl partial final group */
    j     .Lprepared
    addiu t6, t6, -1
.Lshortk:
    srl   v1, t0, 3
    sll   a2, v1, 5
.Lprepared:
    move  k0, t1
    waitdma
.Lsweep:
    move  t3, s1
    ori   t9, zero, 0x200
    mtc0  t9, $0
    mtc0  t3, $1
    mtc0  t6, $2
    addu  t3, t3, t7
    ori   t8, zero, 0xa00
    move  s7, v1
.Ltile:
    move  t2, t9
    xori  t9, t9, 0x400
    addiu s7, s7, -1
    waitdma
    beqz  s7, .Lhead
    nop
    mtc0  t9, $0
    mtc0  t3, $1
    mtc0  t6, $2
    addu  t3, t3, t7
.Lhead:
    move  t4, t2
    move  t1, zero
    beqz  s6, .Lload
    move  t5, t8
    move  t1, a1
    addu  t5, t5, a2
.Lload:
    lqv   $v08, 0, 0, t1
    lqv   $v09, 0, 16, t1
    lqv   $v10, 0, 32, t1
    lqv   $v11, 0, 48, t1
    lqv   $v12, 0, 64, t1
    lqv   $v13, 0, 80, t1
    lqv   $v14, 0, 96, t1
    lqv   $v15, 0, 112, t1
    beqz  s3, .Ldot
    nop
    lqv   $v16, 0, 128, t1
    lqv   $v17, 0, 144, t1
    lqv   $v18, 0, 160, t1
    lqv   $v19, 0, 176, t1
    lqv   $v20, 0, 192, t1
    lqv   $v21, 0, 208, t1
    lqv   $v22, 0, 224, t1
    lqv   $v23, 0, 240, t1
.Ldot:
    bnez  k0, .Lprefix
    vmudl $v29, $v28, $v28
#include "obj/dot8.inc"
    beqz  s3, .Lextract
    addiu t4, t4, 512
#include "obj/dot16.inc"
    j     .Lextract
    nop
.Lprefix:
    move  v0, k0
#include "obj/short.inc"
.Lextract:
    /* A = 512*dot in ACC. Exact arithmetic shift right by nine:
       (lo*128 >> 16) + md*128 + (hi*128 << 16), taking low 32 bits.
       LPV signed inputs, |A| <= 512*128*128*32767 < 2^39.
       Ignore every saturated destination. VSAR reads accumulator limbs. */
    vsar  $v24, COP2_ACC_LO
    vsar  $v25, COP2_ACC_MD
    vsar  $v26, COP2_ACC_HI
    nop
    vmudl $v29, $v24, $v27.e0
    vmadn $v29, $v25, $v27.e0
    vmadh $v29, $v26, $v27.e0
    vsar  $v30, COP2_ACC_LO
    vsar  $v31, COP2_ACC_MD
    or    t0, s4, s6
    nop
    nop
    sqv   $v30, 0, 0, t5
    sqv   $v31, 0, 16, t5
    bnez  t0, .Ladvance
    nop
    j     .Lhead
    ori   s6, zero, 1
.Ladvance:
    and   s6, s6, s4
    bnez  s7, .Ltile
    addiu t8, t8, 32
    beqz  s4, .Lout
    nop
    beqz  s6, .Lsweep
    ori   s6, zero, 1
.Lout:
    ori   t9, zero, 0xa00
    sll   t0, a2, 1
    addiu t0, t0, -1
    beqz  a3, .Lpublish
    ori   t1, zero, 512
    bnez  s3, .Lpublish
    subu  t1, t1, a2
    sll   t1, t1, 20
    addiu t0, a2, -1
    ori   t0, t0, 0x1000
    or    t0, t0, t1
.Lpublish:
    mtc0  t9, $0
    mtc0  s2, $1
    mtc0  t0, $3
    waitdma
    /* Only command zero can request an additional descriptor. */
    lw    t0, 28(a0)
    ori   t1, zero, 0xf00
    xor   t1, a0, t1
    sltiu t1, t1, 1
    and   t0, t0, t1
    bnez  t0, .Lcommand
    addiu a0, a0, 32
    ori   t0, zero, 0x4751
    sw    t0, 0xf18(zero)
    break
    nop

.data
.balign 8
.word 0, 0
