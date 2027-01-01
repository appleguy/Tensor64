/* Native Q8_0, positive normal half exponents E-4..E, 5<=E<=30.
 * Keep the table unchanged. Gather four little-endian scales, expand
 * them exactly to integers, and overlap expansion with 128 weights.
 * v30 contains cutoffs E-3..E, min, exclusive end, masks. v31 powers.
 * v26 sums D>>10 in its first four lanes. */
.balign 8
group:
    addiu t3,t1,48
    lbv $v15,0,-49,t3
    lbv $v15,1,-50,t3
    lbv $v15,2,-15,t3
    lbv $v15,3,-16,t3
    lbv $v15,4,19,t3
    lbv $v15,5,18,t3
    lbv $v15,6,53,t3
    lbv $v15,7,52,t3

    lqv $v00,0,0,t0
    lqv $v01,0,16,t0
    lqv $v02,0,32,t0
    vge $v13,$v15,$v30.e4
    lqv $v03,0,48,t0
    vand $v16,$v15,$v30.e6
    cfc2 t4,$1
    vlt $v13,$v15,$v30.e5
    lpv $v04,0,0,t1
    lpv $v05,0,8,t1
    cfc2 t5,$1
    vor $v17,$v16,$v30.e7
    lpv $v06,0,16,t1
    vge $v13,$v15,$v30.e0
    lpv $v07,0,24,t1
    vmrg $v18,$v29,$v31.e0
    and t4,t4,t5
    vmulf $v08,$v04,$v00
    andi t4,t4,15
    vmacf $v08,$v05,$v01
    addiu t4,t4,-15
    vmacf $v08,$v06,$v02
    addiu t1,t1,34
    vmacf $v08,$v07,$v03
    bnez t4,bad
    nop

    lqv $v00,0,64,t0
    lqv $v01,0,80,t0
    lqv $v02,0,96,t0
    vge $v13,$v15,$v30.e1
    lqv $v03,0,112,t0
    lpv $v04,0,0,t1
    vand $v19,$v28,$v31.e2
    lpv $v05,0,8,t1
    lpv $v06,0,16,t1
    lpv $v07,0,24,t1
    vmrg $v18,$v19,$v18
    addiu t1,t1,34
    vmulf $v09,$v04,$v00
    lqv $v00,0,128,t0
    vmacf $v09,$v05,$v01
    lqv $v01,0,144,t0
    vmacf $v09,$v06,$v02
    lqv $v02,0,160,t0
    vmacf $v09,$v07,$v03
    lqv $v03,0,176,t0
    vge $v13,$v15,$v30.e2
    lpv $v04,0,0,t1
    vmrg $v18,$v21,$v18
    lpv $v05,0,8,t1
    vge $v13,$v15,$v30.e3
    lpv $v06,0,16,t1
    lpv $v07,0,24,t1
    vmrg $v18,$v22,$v18
    addiu t1,t1,34
    vmulf $v10,$v04,$v00
    lqv $v00,0,192,t0
    vmacf $v10,$v05,$v01
    lqv $v01,0,208,t0
    vmacf $v10,$v06,$v02
    lqv $v02,0,224,t0
    vmacf $v10,$v07,$v03
    lqv $v03,0,240,t0
    vmudn $v18,$v17,$v18
    lpv $v04,0,0,t1
    lpv $v05,0,8,t1
    lpv $v06,0,16,t1
    lpv $v07,0,24,t1
    vmudl $v19,$v18,$v31.e5
    addiu t1,t1,34
    vmulf $v11,$v04,$v00
    addiu t0,t0,256
    vmacf $v11,$v05,$v01
    vmacf $v11,$v06,$v02
    vmacf $v11,$v07,$v03
    vmulf $v12,$v08,$v18.e0
    vmacf $v12,$v09,$v18.e1
    vmacf $v12,$v10,$v18.e2
    vmacf $v12,$v11,$v18.e3
    vsar $v13,COP2_ACC_MD
    vsar $v14,COP2_ACC_HI
    vadd $v26,$v26,$v19
    nop
    vaddc $v24,$v24,$v13
    bne t0,t2,group
    vadd $v25,$v25,$v14
