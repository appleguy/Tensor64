/* Shared SP epilogue. Input signed dot v14:v13, binary16 v15, t2
 * 64-byte return, table v30. Pair the word stores with independent
 * VU operations. Preserve signed zeros. No float approximation. */
    vxor $v22, $v22, $v22
    ssv $v14, 0, 0, t2
    vand $v16, $v15, $v30.e1
    ssv $v13, 0, 2, t2
    vand $v17, $v15, $v30.e2
    ssv $v14, 2, 4, t2
    vor $v18, $v22, $v30.e3    /* 1024 */
    ssv $v13, 2, 6, t2
    vadd $v31, $v22, $v22      /* discard incoming VCO */
    ssv $v14, 4, 8, t2
    vadd $v19, $v22, $v30.e4   /* bias 112 << 7 */
    ssv $v13, 4, 10, t2
    vsub $v20, $v22, $v30.e5   /* zero uses 1024 >> 3 minus 128 */
    ssv $v14, 6, 12, t2
    vadd $v21, $v19, $v19
    ssv $v13, 6, 14, t2
    vge $v31, $v16, $v30.e7
    ssv $v14, 8, 16, t2
    vmrg $v19, $v21, $v19      /* exp=31 gets 224 << 7 */
    ssv $v13, 8, 18, t2
    veq $v31, $v16, $v22
    ssv $v14, 10, 20, t2
    vmrg $v16, $v18, $v16
    ssv $v13, 10, 22, t2
    vmrg $v19, $v20, $v19
    ssv $v14, 12, 24, t2
    vlt $v31, $v16, $v30.e3
    ssv $v13, 12, 26, t2
    cfc2 t5, $1
    ssv $v14, 14, 28, t2
    ssv $v13, 14, 30, t2
    andi t5, t5, 255
    beqz t5, .Lwide
    nop
.Ltiny:
    /* Subnormal lanes double their significand while decrementing
     * the biased exponent. No more than ten passes for finite h. */
    vadd $v23, $v16, $v16
    vsub $v24, $v19, $v30.e5
    vlt $v31, $v16, $v30.e3
    vmrg $v16, $v23, $v16
    vmrg $v19, $v24, $v19
    vlt $v31, $v16, $v30.e3
    cfc2 t5, $1
    nop
    nop
    andi t5, t5, 255
    bnez t5, .Ltiny
    nop
.Lwide:
    vmudl $v23, $v16, $v30.e6
    vmudn $v24, $v16, $v30.e6
    vadd $v23, $v23, $v19
    ssv $v24, 0, 34, t2
    ssv $v24, 2, 38, t2
    vor $v23, $v23, $v17
    ssv $v24, 4, 42, t2
    ssv $v24, 6, 46, t2
    ssv $v23, 0, 32, t2
    ssv $v23, 2, 36, t2
    ssv $v23, 4, 40, t2
    ssv $v23, 6, 44, t2
.irp n,8,10,12,14
    ssv $v23, \n, 2*\n+32, t2
    ssv $v24, \n, 2*\n+34, t2
.endr
