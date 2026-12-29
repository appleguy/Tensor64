/* Appended after the scheduled affine tile's final VSAR by run_q4_ready.
 * v06:v07 P, v11:v09 N, v20 constants, t2 return, t7 scale base.
 * SSV is a scalar-side store. Pair it with independent vector work.
 * Keep all 16 signed results intact until both planes have been stored. */
    ori t0, zero, 0xfb0
    lqv $v21, 0, 0, t0
    lqv $v00, 0, 128, t7
    lqv $v01, 0, 144, t7
    vxor $v22, $v22, $v22
    ssv $v06,  0,  0, t2
    ssv $v07,  0,  2, t2
    vadd $v31, $v22, $v22     /* discard incoming VCO */
    ssv $v11,  0, 32, t2
    vand $v02, $v00, $v20.e3  /* unsigned half magnitudes */
    ssv $v09,  0, 34, t2
    vand $v03, $v01, $v20.e3
    ssv $v06,  2,  4, t2
    vor $v25, $v22, $v20.e7   /* exponent 31 needs bias +224 */
    ssv $v07,  2,  6, t2
    vor $v23, $v22, $v21.e0   /* 1024 */
    ssv $v11,  2, 36, t2
    vor $v24, $v22, $v21.e1   /* -128 */
    ssv $v09,  2, 38, t2
    vge $v31, $v02, $v20.e5
    ssv $v06,  4,  8, t2
    vand $v04, $v00, $v20.e4  /* signed zeros keep their sign */
    ssv $v07,  4, 10, t2
    vmrg $v12, $v25, $v20.e6
    ssv $v11,  4, 40, t2
    vge $v31, $v03, $v20.e5
    ssv $v09,  4, 42, t2
    vand $v05, $v01, $v20.e4
    ssv $v06,  6, 12, t2
    vmrg $v13, $v25, $v20.e6
    ssv $v07,  6, 14, t2
    veq $v31, $v02, $v22
    ssv $v11,  6, 44, t2
    vmrg $v02, $v23, $v02     /* zero represented as 1024>>3 minus 128 */
    ssv $v09,  6, 46, t2
    vmrg $v12, $v24, $v12
    ssv $v06,  8, 16, t2
    veq $v31, $v03, $v22
    ssv $v07,  8, 18, t2
    vmrg $v03, $v23, $v03
    ssv $v11,  8, 48, t2
    vmrg $v13, $v24, $v13
    ssv $v09,  8, 50, t2
    vlt $v31, $v02, $v21.e0
    ssv $v06, 10, 20, t2
    ssv $v07, 10, 22, t2
    cfc2 t3, $1
    ssv $v11, 10, 52, t2
    vlt $v31, $v03, $v21.e0
    ssv $v09, 10, 54, t2
    ssv $v06, 12, 24, t2
    cfc2 t4, $1
    ssv $v07, 12, 26, t2
    ssv $v11, 12, 56, t2
    or t3, t3, t4
    andi t3, t3, 255
    bnez t3, .Ltiny
    ssv $v09, 12, 58, t2
.Lwiden:
    ssv $v06, 14, 28, t2
    vmudl $v14, $v02, $v20.e1
    ssv $v07, 14, 30, t2
    vmudl $v15, $v03, $v20.e1
    ssv $v11, 14, 60, t2
    vmudn $v16, $v02, $v20.e1
    ssv $v09, 14, 62, t2
    vmudn $v17, $v03, $v20.e1
    vadd $v14, $v14, $v12
    vadd $v15, $v15, $v13
    ssv $v16, 0, 66, t2
    ssv $v17, 0, 98, t2
    ssv $v16, 2, 70, t2
    vor $v14, $v14, $v04
    ssv $v17, 2, 102, t2
    vor $v15, $v15, $v05
    ssv $v16, 4, 74, t2
    ssv $v17, 4, 106, t2
    ssv $v14, 0, 64, t2
    ssv $v15, 0, 96, t2
    ssv $v14, 2, 68, t2
    ssv $v15, 2, 100, t2
    ssv $v14, 4, 72, t2
    ssv $v15, 4, 104, t2
.irp n,6,8,10,12,14
    ssv $v14, \n, 2*\n+64, t2
    ssv $v16, \n, 2*\n+66, t2
    ssv $v15, \n, 2*\n+96, t2
    ssv $v17, \n, 2*\n+98, t2
.endr
    jr ra
    nop
.Ltiny:
    /* Only nonzero subnormals can enter. At most ten actual shifts.
     * One doubling of the payload subtracts one from the FP32 exponent. */
    vadd $v26, $v02, $v02
    vsub $v27, $v12, $v21.e2
    vadd $v28, $v03, $v03
    vsub $v29, $v13, $v21.e2
    vlt $v31, $v02, $v21.e0
    vmrg $v02, $v26, $v02
    vmrg $v12, $v27, $v12
    vlt $v31, $v03, $v21.e0
    vmrg $v03, $v28, $v03
    vmrg $v13, $v29, $v13
    vlt $v31, $v02, $v21.e0
    cfc2 t3, $1
    vlt $v31, $v03, $v21.e0
    cfc2 t4, $1
    nop
    or t3, t3, t4
    andi t3, t3, 255
    bnez t3, .Ltiny
    nop
    b .Lwiden
    nop
.balign 8
