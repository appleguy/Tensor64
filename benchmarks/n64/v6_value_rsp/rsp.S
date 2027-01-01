#include <rsp.inc>

.set noreorder
.text
.balign 32
.globl value_entry
value_entry:
    addiu t0, zero, 0x800  /* 8 groups of signed i16 activations */
    addiu t1, zero, 0      /* 8 groups of rows-transposed signed weight bytes */
    addiu t2, zero, 0xa00  /* 8 pairs of 16-byte accumulator slices */
#ifdef T64_Q8_RUNTIME_GROUPS
    lw t3, 0xc00(zero)
#else
    addiu t3, zero, 8
#endif

/* LPV yields a signed weight times 256. VMUDH and VMADH shift the
 * signed product another 16 bits, so ACC = dot * 2^24. */
.macro products init, off, act
    lpv $v04, 0, (\off+0), t1
    lpv $v05, 0, (\off+8), t1
    lpv $v06, 0, (\off+16), t1
    lpv $v07, 0, (\off+24), t1
    \init $v12, $v04, \act\().e0
    vmadh $v12, $v05, \act\().e1
    lpv $v08, 0, (\off+32), t1
    lpv $v09, 0, (\off+40), t1
    lpv $v10, 0, (\off+48), t1
    lpv $v11, 0, (\off+56), t1
    vmadh $v12, $v06, \act\().e2
    vmadh $v12, $v07, \act\().e3
    vmadh $v12, $v08, \act\().e4
    vmadh $v12, $v09, \act\().e5
    vmadh $v12, $v10, \act\().e6
    vmadh $v12, $v11, \act\().e7
.endm

group_loop:
    lqv $v00, 0, 0, t0
    lqv $v01, 0, 16, t0
    lqv $v02, 0, 32, t0
    lqv $v03, 0, 48, t0
    products vmudh, 0, $v00
    products vmadh, 64, $v01
    products vmadh, 128, $v02
    products vmadh, 192, $v03
    vsar $v13, COP2_ACC_HI
    vsar $v14, COP2_ACC_MD
    addiu t0, t0, 64
    addiu t1, t1, 256
    addiu t3, t3, -1
    sqv $v13, 0, 0, t2
    sqv $v14, 0, 16, t2
    bnez t3, group_loop
    addiu t2, t2, 32
    break
    nop
