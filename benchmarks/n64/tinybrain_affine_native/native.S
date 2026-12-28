#include <rsp.inc>
.set noreorder
.text
.balign 8

/* Four unchanged GGUF rows per launch. Each returned group has two signed
 * four-lane sums, stored in lane-0 then lane-4 order. */
    addiu t0, zero, 0x700  /* signed shifted activation vectors */
    addiu t1, zero, 16     /* first bytes after the GGUF metadata */
    addiu t2, zero, 0xd40 /* return groups */
    lw t8, 0xf00(zero)    /* blocks per row */
    addiu t7, zero, 4
    addiu t6, zero, 0x0f00
    mtc2 t6, $v29, 0
    addiu t6, zero, -4096
    mtc2 t6, $v30, 0
    vadd $v31, $v31, $v31 /* clear incoming VCO */

.macro dot mask
    lqv $v00, 0, 0, t0
    lqv $v01, 0, 16, t0
    lqv $v02, 0, 32, t0
    lqv $v03, 0, 48, t0
    vand $v08, $v04, \mask\().e0
    vand $v09, $v05, \mask\().e0
    vand $v10, $v06, \mask\().e0
    vand $v11, $v07, \mask\().e0
    vmudm $v12, $v00, $v08
    vmadm $v12, $v01, $v09
    vmadm $v12, $v02, $v10
    vmadm $v12, $v03, $v11
    vsar $v13, COP2_ACC_MD
    vadd $v14, $v13, $v13.q1
    vadd $v15, $v14, $v14.h2
    ssv $v15, 0, 0, t2
    ssv $v15, 8, 2, t2
    addiu t0, t0, 64
    addiu t2, t2, 4
.endm

row_loop:
    addiu t0, zero, 0x700
    or t3, t8, zero
block_loop:
    addiu t4, zero, 4
pair_loop:
    lpv $v04, 0, 0, t1
    lpv $v05, 0, 8, t1
    lpv $v06, 0, 16, t1
    lpv $v07, 0, 24, t1
    dot $v29
    dot $v30
    addiu t4, t4, -1
    bnez t4, pair_loop
    addiu t1, t1, 32
    addiu t3, t3, -1
    bnez t3, block_loop
    addiu t1, t1, 16
    addiu t7, t7, -1
    bnez t7, row_loop
    nop
    break
    nop
.balign 8
