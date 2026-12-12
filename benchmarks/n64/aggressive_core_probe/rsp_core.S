#include <rsp.inc>

.set noreorder
.set noat
.text
.globl _start

/* DMEM: x [000,400), ping [400,800), pong [800,c00),
 * stripe [c00,c80), args [f00,f18). CP0 0/1/2/3 = DMEM,DRAM,RD_LEN,WR_LEN.
 * 8 weights per LPV, one sign-extended Q7 row per ACC lane.
 * Never read weights in the active DMA bank. New data is visible only at BUSY=0.
 */
.macro waitdma
1:
    mfc0  t0, $4
    andi  t0, t0, 0x0c
    bnez  t0, 1b
    nop
.endm

.macro in dmem, dram, len
    mtc0  \dmem, $0
    mtc0  \dram, $1
    ori   t0, zero, \len
    mtc0  t0, $2
.endm

/* Independent LPV on either side of most VMACFs; at least seven
 * VMACFs from an LPV's refill to the next use of that register.
 */
.macro dot8 ax, bias
    vmacf $v28, $v00, \ax\().e0
    lpv   $v07, 0, (\bias+56), t4
    vmacf $v28, $v01, \ax\().e1
    lpv   $v00, 0, (\bias+64), t4
    vmacf $v28, $v02, \ax\().e2
    lpv   $v01, 0, (\bias+72), t4
    vmacf $v28, $v03, \ax\().e3
    lpv   $v02, 0, (\bias+80), t4
    vmacf $v28, $v04, \ax\().e4
    lpv   $v03, 0, (\bias+88), t4
    vmacf $v28, $v05, \ax\().e5
    lpv   $v04, 0, (\bias+96), t4
    vmacf $v28, $v06, \ax\().e6
    lpv   $v05, 0, (\bias+104), t4
    vmacf $v28, $v07, \ax\().e7
    lpv   $v06, 0, (\bias+112), t4
.endm

.macro tail8 ax, bias
    vmacf $v28, $v00, \ax\().e0
    lpv   $v07, 0, (\bias+56), t4
    vmacf $v28, $v01, \ax\().e1
    vmacf $v28, $v02, \ax\().e2
    vmacf $v28, $v03, \ax\().e3
    vmacf $v28, $v04, \ax\().e4
    vmacf $v28, $v05, \ax\().e5
    vmacf $v28, $v06, \ax\().e6
    vmacf $v28, $v07, \ax\().e7
.endm

_start:
    lw    s0, 0xf00(zero)    /* x physical */
    lw    s1, 0xf04(zero)    /* weight physical */
    lw    s2, 0xf08(zero)    /* output physical */
    lw    s3, 0xf0c(zero)    /* stripes */
    lw    s7, 0xf14(zero)    /* serial SP-DMA control */
    move  s4, zero          /* stripes published */
    vxor  $v31, $v31, $v31
    in zero, s0, 1023
    waitdma
.Lstripe:
    ori   s5, zero, 0x400
    in s5, s1, 1023
    addiu s1, s1, 1024
    ori   s6, zero, 0xc00
.Ltile:
    vmulf $v28, $v31, $v31
    move  t3, zero          /* activation DMEM cursor */
.Lblock:
    waitdma                 /* DMA into current ping/pong has landed */
    xori  t7, s5, 0xc00    /* swap ping and pong */
    ori   t6, zero, 768
    bne   t3, t6, .Lnext    /* next block within this tile */
    ori   t5, zero, 0xc70
    beq   s6, t5, .Lcalc    /* no prefetch past stripe end */
    nop
.Lnext:
    in t7, s1, 1023
    addiu s1, s1, 1024
    beqz  s7, .Lcalc
    nop
    waitdma
.Lcalc:
    addiu t4, s5, 512     /* signed LPV displacement covers the entire 1 KiB */
.p2align 3
.Ldot128:
    lqv   $v08, 0, 0, t3
    lqv   $v09, 0, 16, t3
    lqv   $v10, 0, 32, t3
    lqv   $v11, 0, 48, t3
    lqv   $v12, 0, 64, t3
    lqv   $v13, 0, 80, t3
    lqv   $v14, 0, 96, t3
    lqv   $v15, 0, 112, t3
    lqv   $v16, 0, 128, t3
    lqv   $v17, 0, 144, t3
    lqv   $v18, 0, 160, t3
    lqv   $v19, 0, 176, t3
    lqv   $v20, 0, 192, t3
    lqv   $v21, 0, 208, t3
    lqv   $v22, 0, 224, t3
    lqv   $v23, 0, 240, t3
    lpv   $v00, 0, -512, t4
    lpv   $v01, 0, -504, t4
    lpv   $v02, 0, -496, t4
    lpv   $v03, 0, -488, t4
    lpv   $v04, 0, -480, t4
    lpv   $v05, 0, -472, t4
    lpv   $v06, 0, -464, t4
    dot8 $v08, -512
    dot8 $v09, -448
    dot8 $v10, -384
    dot8 $v11, -320
    dot8 $v12, -256
    dot8 $v13, -192
    dot8 $v14, -128
    dot8 $v15, -64
    dot8 $v16, 0
    dot8 $v17, 64
    dot8 $v18, 128
    dot8 $v19, 192
    dot8 $v20, 256
    dot8 $v21, 320
    dot8 $v22, 384
    tail8 $v23, 448
    addiu t3, t3, 256
.Ldot128_end:
    ori   t5, zero, 1024
    bne   t3, t5, .Lblock
    move  s5, t7
    sqv   $v28, 0, 0, s6
    addiu s6, s6, 16
    ori   t5, zero, 0xc80
    bne   s6, t5, .Ltile
    nop

    /* No lookahead launched on the last block of the stripe. */
    ori   t7, zero, 0xc00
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
