/* Appended after the scheduled affine tile's final VSAR by run_q4_ready.
 * Live v06:v07 P, v11:v09 N, v20 constants, t2 return, t7 scale base.
 * No FP arithmetic is reassociated. SSV addresses byte elements on BE.
 * Reuse the dead dot registers only after the final accumulator read. */
    ori t0, zero, 0xfb0
    lqv $v21, 0, 0, t0
    addiu t7, t7, 128
    ori t1, zero, 2
    vxor $v22, $v22, $v22
    vadd $v31, $v22, $v22       /* clear inherited VCO */
    vor $v23, $v22, $v21.e0    /* +1024 */
    vor $v24, $v22, $v21.e1    /* -128 */
.irp n,0,2,4,6,8,10,12,14
    ssv $v06, \n, 2*\n, t2
    ssv $v07, \n, 2*\n+2, t2
    ssv $v11, \n, 2*\n+32, t2
    ssv $v09, \n, 2*\n+34, t2
.endr
    addiu t2, t2, 64
.Lplane:
    lqv $v00, 0, 0, t7
    addiu t7, t7, 16
    addiu t1, t1, -1
    nop
    vand $v01, $v00, $v20.e3  /* magnitude */
    vand $v02, $v00, $v20.e4  /* sign */
    vor $v03, $v22, $v20.e7   /* exceptional exponent rebias */
    nop
    vge $v31, $v01, $v20.e5
    nop
    vmrg $v03, $v03, $v20.e6
    veq $v31, $v01, $v22
    vmrg $v01, $v23, $v01     /* zero uses 1024>>3 plus -128 */
    vmrg $v03, $v24, $v03
    nop
    nop
.Lnormalize:
    vlt $v31, $v01, $v21.e0   /* only nonzero subnormals still <1024 */
    cfc2 t3, $1
    vadd $v04, $v01, $v01
    vsub $v05, $v03, $v21.e2
    andi t3, t3, 255
    beqz t3, .Lexpanded
    nop
    vmrg $v01, $v04, $v01
    vmrg $v03, $v05, $v03
    b .Lnormalize
    nop
.Lexpanded:
    vmudl $v04, $v01, $v20.e1
    vmudn $v05, $v01, $v20.e1
    nop
    nop
    vadd $v04, $v04, $v03
    nop
    nop
    nop
    vor $v04, $v04, $v02
    nop
    nop
    nop
.irp n,0,2,4,6,8,10,12,14
    ssv $v04, \n, 2*\n, t2
    ssv $v05, \n, 2*\n+2, t2
.endr
    bnez t1, .Lplane
    addiu t2, t2, 32
    jr ra
    nop
.balign 8
