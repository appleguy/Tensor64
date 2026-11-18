#include <rsp.inc>
.set noreorder
.set at
.text
.globl _start
_start:
    lw s1, 0(zero)
    lqv $v24, 0, 16, zero
    lqv $v25, 0, 32, zero
    lqv $v26, 0, 48, zero
    lqv $v27, 0, 64, zero
    addiu t9, zero, 256
    lqv $v22, 0, 80, zero
    lqv $v23, 0, 96, zero
    addiu t7, zero, 3072
.Lrep:
    # LOOP_BEGIN
    addiu t8, zero, 768
    lqv $v28, 0, 0, t9
    vxor $v20, $v20, $v20
    vxor $v21, $v21, $v21
    lqv $v16, 0, 0, t8
    lqv $v17, 0, 16, t8
    lqv $v18, 0, 32, t8
    lqv $v19, 0, 48, t8
    lqv $v22, 0, 512, t8
    vand $v00, $v16, $v24
    vand $v04, $v17, $v24
    vand $v08, $v18, $v24
    vand $v12, $v19, $v24
    vmudl $v01, $v16, $v25
    vmudl $v05, $v17, $v25
    vmudl $v09, $v18, $v25
    vmudl $v13, $v19, $v25
    vmudl $v02, $v16, $v26
    vmudl $v06, $v17, $v26
    vmudl $v10, $v18, $v26
    vmudl $v14, $v19, $v26
    vand $v01, $v01, $v24
    vand $v05, $v05, $v24
    vand $v09, $v09, $v24
    vand $v13, $v13, $v24
    vmudl $v03, $v16, $v27
    vmudl $v07, $v17, $v27
    vmudl $v11, $v18, $v27
    vmudl $v15, $v19, $v27
    vand $v02, $v02, $v24
    vand $v06, $v06, $v24
    vand $v10, $v10, $v24
    vand $v14, $v14, $v24
    vmudh $v00, $v00, $v22
    vmudh $v01, $v01, $v22
    vmudh $v02, $v02, $v22
    vmudh $v03, $v03, $v22
    vmudh $v04, $v04, $v22
    vmudh $v05, $v05, $v22
    vmudh $v06, $v06, $v22
    vmudh $v07, $v07, $v22
    vmudh $v08, $v08, $v22
    vmudh $v09, $v09, $v22
    vmudh $v10, $v10, $v22
    vmudh $v11, $v11, $v22
    vmudh $v12, $v12, $v22
    vmudh $v13, $v13, $v22
    vmudh $v14, $v14, $v22
    vmudh $v15, $v15, $v22
    lqv $v29, 0, 16, t9
    vmudh $v30, $v00, $v28.e0
    vmadh $v30, $v01, $v28.e1
    vmadh $v30, $v02, $v28.e2
    vmadh $v30, $v03, $v28.e3
    vmadh $v30, $v04, $v28.e4
    vmadh $v30, $v05, $v28.e5
    vmadh $v30, $v06, $v28.e6
    vmadh $v30, $v07, $v28.e7
    lqv $v28, 0, 32, t9
    vmadh $v30, $v08, $v29.e0
    vmadh $v30, $v09, $v29.e1
    vmadh $v30, $v10, $v29.e2
    vmadh $v30, $v11, $v29.e3
    vmadh $v30, $v12, $v29.e4
    vmadh $v30, $v13, $v29.e5
    vmadh $v30, $v14, $v29.e6
    vmadh $v30, $v15, $v29.e7
    vsar $v30, COP2_ACC_MD
    vsar $v31, COP2_ACC_HI
    vaddc $v20, $v20, $v30
    vadd $v21, $v21, $v31
    lqv $v16, 0, 64, t8
    lqv $v17, 0, 80, t8
    lqv $v18, 0, 96, t8
    lqv $v19, 0, 112, t8
    vand $v00, $v16, $v24
    vand $v04, $v17, $v24
    vand $v08, $v18, $v24
    vand $v12, $v19, $v24
    vmudl $v01, $v16, $v25
    vmudl $v05, $v17, $v25
    vmudl $v09, $v18, $v25
    vmudl $v13, $v19, $v25
    vmudl $v02, $v16, $v26
    vmudl $v06, $v17, $v26
    vmudl $v10, $v18, $v26
    vmudl $v14, $v19, $v26
    vand $v01, $v01, $v24
    vand $v05, $v05, $v24
    vand $v09, $v09, $v24
    vand $v13, $v13, $v24
    vmudl $v03, $v16, $v27
    vmudl $v07, $v17, $v27
    vmudl $v11, $v18, $v27
    vmudl $v15, $v19, $v27
    vand $v02, $v02, $v24
    vand $v06, $v06, $v24
    vand $v10, $v10, $v24
    vand $v14, $v14, $v24
    vmudh $v00, $v00, $v22
    vmudh $v01, $v01, $v22
    vmudh $v02, $v02, $v22
    vmudh $v03, $v03, $v22
    vmudh $v04, $v04, $v22
    vmudh $v05, $v05, $v22
    vmudh $v06, $v06, $v22
    vmudh $v07, $v07, $v22
    vmudh $v08, $v08, $v22
    vmudh $v09, $v09, $v22
    vmudh $v10, $v10, $v22
    vmudh $v11, $v11, $v22
    vmudh $v12, $v12, $v22
    vmudh $v13, $v13, $v22
    vmudh $v14, $v14, $v22
    vmudh $v15, $v15, $v22
    lqv $v29, 0, 48, t9
    vmudh $v30, $v00, $v28.e0
    vmadh $v30, $v01, $v28.e1
    vmadh $v30, $v02, $v28.e2
    vmadh $v30, $v03, $v28.e3
    vmadh $v30, $v04, $v28.e4
    vmadh $v30, $v05, $v28.e5
    vmadh $v30, $v06, $v28.e6
    vmadh $v30, $v07, $v28.e7
    lqv $v28, 0, 64, t9
    vmadh $v30, $v08, $v29.e0
    vmadh $v30, $v09, $v29.e1
    vmadh $v30, $v10, $v29.e2
    vmadh $v30, $v11, $v29.e3
    vmadh $v30, $v12, $v29.e4
    vmadh $v30, $v13, $v29.e5
    vmadh $v30, $v14, $v29.e6
    vmadh $v30, $v15, $v29.e7
    vsar $v30, COP2_ACC_MD
    vsar $v31, COP2_ACC_HI
    vaddc $v20, $v20, $v30
    vadd $v21, $v21, $v31
    lqv $v16, 0, 128, t8
    lqv $v17, 0, 144, t8
    lqv $v18, 0, 160, t8
    lqv $v19, 0, 176, t8
    lqv $v22, 0, 528, t8
    vand $v00, $v16, $v24
    vand $v04, $v17, $v24
    vand $v08, $v18, $v24
    vand $v12, $v19, $v24
    vmudl $v01, $v16, $v25
    vmudl $v05, $v17, $v25
    vmudl $v09, $v18, $v25
    vmudl $v13, $v19, $v25
    vmudl $v02, $v16, $v26
    vmudl $v06, $v17, $v26
    vmudl $v10, $v18, $v26
    vmudl $v14, $v19, $v26
    vand $v01, $v01, $v24
    vand $v05, $v05, $v24
    vand $v09, $v09, $v24
    vand $v13, $v13, $v24
    vmudl $v03, $v16, $v27
    vmudl $v07, $v17, $v27
    vmudl $v11, $v18, $v27
    vmudl $v15, $v19, $v27
    vand $v02, $v02, $v24
    vand $v06, $v06, $v24
    vand $v10, $v10, $v24
    vand $v14, $v14, $v24
    vmudh $v00, $v00, $v22
    vmudh $v01, $v01, $v22
    vmudh $v02, $v02, $v22
    vmudh $v03, $v03, $v22
    vmudh $v04, $v04, $v22
    vmudh $v05, $v05, $v22
    vmudh $v06, $v06, $v22
    vmudh $v07, $v07, $v22
    vmudh $v08, $v08, $v22
    vmudh $v09, $v09, $v22
    vmudh $v10, $v10, $v22
    vmudh $v11, $v11, $v22
    vmudh $v12, $v12, $v22
    vmudh $v13, $v13, $v22
    vmudh $v14, $v14, $v22
    vmudh $v15, $v15, $v22
    lqv $v29, 0, 80, t9
    vmudh $v30, $v00, $v28.e0
    vmadh $v30, $v01, $v28.e1
    vmadh $v30, $v02, $v28.e2
    vmadh $v30, $v03, $v28.e3
    vmadh $v30, $v04, $v28.e4
    vmadh $v30, $v05, $v28.e5
    vmadh $v30, $v06, $v28.e6
    vmadh $v30, $v07, $v28.e7
    lqv $v28, 0, 96, t9
    vmadh $v30, $v08, $v29.e0
    vmadh $v30, $v09, $v29.e1
    vmadh $v30, $v10, $v29.e2
    vmadh $v30, $v11, $v29.e3
    vmadh $v30, $v12, $v29.e4
    vmadh $v30, $v13, $v29.e5
    vmadh $v30, $v14, $v29.e6
    vmadh $v30, $v15, $v29.e7
    vsar $v30, COP2_ACC_MD
    vsar $v31, COP2_ACC_HI
    vaddc $v20, $v20, $v30
    vadd $v21, $v21, $v31
    lqv $v16, 0, 192, t8
    lqv $v17, 0, 208, t8
    lqv $v18, 0, 224, t8
    lqv $v19, 0, 240, t8
    vand $v00, $v16, $v24
    vand $v04, $v17, $v24
    vand $v08, $v18, $v24
    vand $v12, $v19, $v24
    vmudl $v01, $v16, $v25
    vmudl $v05, $v17, $v25
    vmudl $v09, $v18, $v25
    vmudl $v13, $v19, $v25
    vmudl $v02, $v16, $v26
    vmudl $v06, $v17, $v26
    vmudl $v10, $v18, $v26
    vmudl $v14, $v19, $v26
    vand $v01, $v01, $v24
    vand $v05, $v05, $v24
    vand $v09, $v09, $v24
    vand $v13, $v13, $v24
    vmudl $v03, $v16, $v27
    vmudl $v07, $v17, $v27
    vmudl $v11, $v18, $v27
    vmudl $v15, $v19, $v27
    vand $v02, $v02, $v24
    vand $v06, $v06, $v24
    vand $v10, $v10, $v24
    vand $v14, $v14, $v24
    vmudh $v00, $v00, $v22
    vmudh $v01, $v01, $v22
    vmudh $v02, $v02, $v22
    vmudh $v03, $v03, $v22
    vmudh $v04, $v04, $v22
    vmudh $v05, $v05, $v22
    vmudh $v06, $v06, $v22
    vmudh $v07, $v07, $v22
    vmudh $v08, $v08, $v22
    vmudh $v09, $v09, $v22
    vmudh $v10, $v10, $v22
    vmudh $v11, $v11, $v22
    vmudh $v12, $v12, $v22
    vmudh $v13, $v13, $v22
    vmudh $v14, $v14, $v22
    vmudh $v15, $v15, $v22
    lqv $v29, 0, 112, t9
    vmudh $v30, $v00, $v28.e0
    vmadh $v30, $v01, $v28.e1
    vmadh $v30, $v02, $v28.e2
    vmadh $v30, $v03, $v28.e3
    vmadh $v30, $v04, $v28.e4
    vmadh $v30, $v05, $v28.e5
    vmadh $v30, $v06, $v28.e6
    vmadh $v30, $v07, $v28.e7
    lqv $v28, 0, 128, t9
    vmadh $v30, $v08, $v29.e0
    vmadh $v30, $v09, $v29.e1
    vmadh $v30, $v10, $v29.e2
    vmadh $v30, $v11, $v29.e3
    vmadh $v30, $v12, $v29.e4
    vmadh $v30, $v13, $v29.e5
    vmadh $v30, $v14, $v29.e6
    vmadh $v30, $v15, $v29.e7
    vsar $v30, COP2_ACC_MD
    vsar $v31, COP2_ACC_HI
    vaddc $v20, $v20, $v30
    vadd $v21, $v21, $v31
    lqv $v16, 0, 256, t8
    lqv $v17, 0, 272, t8
    lqv $v18, 0, 288, t8
    lqv $v19, 0, 304, t8
    lqv $v22, 0, 544, t8
    vand $v00, $v16, $v24
    vand $v04, $v17, $v24
    vand $v08, $v18, $v24
    vand $v12, $v19, $v24
    vmudl $v01, $v16, $v25
    vmudl $v05, $v17, $v25
    vmudl $v09, $v18, $v25
    vmudl $v13, $v19, $v25
    vmudl $v02, $v16, $v26
    vmudl $v06, $v17, $v26
    vmudl $v10, $v18, $v26
    vmudl $v14, $v19, $v26
    vand $v01, $v01, $v24
    vand $v05, $v05, $v24
    vand $v09, $v09, $v24
    vand $v13, $v13, $v24
    vmudl $v03, $v16, $v27
    vmudl $v07, $v17, $v27
    vmudl $v11, $v18, $v27
    vmudl $v15, $v19, $v27
    vand $v02, $v02, $v24
    vand $v06, $v06, $v24
    vand $v10, $v10, $v24
    vand $v14, $v14, $v24
    vmudh $v00, $v00, $v22
    vmudh $v01, $v01, $v22
    vmudh $v02, $v02, $v22
    vmudh $v03, $v03, $v22
    vmudh $v04, $v04, $v22
    vmudh $v05, $v05, $v22
    vmudh $v06, $v06, $v22
    vmudh $v07, $v07, $v22
    vmudh $v08, $v08, $v22
    vmudh $v09, $v09, $v22
    vmudh $v10, $v10, $v22
    vmudh $v11, $v11, $v22
    vmudh $v12, $v12, $v22
    vmudh $v13, $v13, $v22
    vmudh $v14, $v14, $v22
    vmudh $v15, $v15, $v22
    lqv $v29, 0, 144, t9
    vmudh $v30, $v00, $v28.e0
    vmadh $v30, $v01, $v28.e1
    vmadh $v30, $v02, $v28.e2
    vmadh $v30, $v03, $v28.e3
    vmadh $v30, $v04, $v28.e4
    vmadh $v30, $v05, $v28.e5
    vmadh $v30, $v06, $v28.e6
    vmadh $v30, $v07, $v28.e7
    lqv $v28, 0, 160, t9
    vmadh $v30, $v08, $v29.e0
    vmadh $v30, $v09, $v29.e1
    vmadh $v30, $v10, $v29.e2
    vmadh $v30, $v11, $v29.e3
    vmadh $v30, $v12, $v29.e4
    vmadh $v30, $v13, $v29.e5
    vmadh $v30, $v14, $v29.e6
    vmadh $v30, $v15, $v29.e7
    vsar $v30, COP2_ACC_MD
    vsar $v31, COP2_ACC_HI
    vaddc $v20, $v20, $v30
    vadd $v21, $v21, $v31
    lqv $v16, 0, 320, t8
    lqv $v17, 0, 336, t8
    lqv $v18, 0, 352, t8
    lqv $v19, 0, 368, t8
    vand $v00, $v16, $v24
    vand $v04, $v17, $v24
    vand $v08, $v18, $v24
    vand $v12, $v19, $v24
    vmudl $v01, $v16, $v25
    vmudl $v05, $v17, $v25
    vmudl $v09, $v18, $v25
    vmudl $v13, $v19, $v25
    vmudl $v02, $v16, $v26
    vmudl $v06, $v17, $v26
    vmudl $v10, $v18, $v26
    vmudl $v14, $v19, $v26
    vand $v01, $v01, $v24
    vand $v05, $v05, $v24
    vand $v09, $v09, $v24
    vand $v13, $v13, $v24
    vmudl $v03, $v16, $v27
    vmudl $v07, $v17, $v27
    vmudl $v11, $v18, $v27
    vmudl $v15, $v19, $v27
    vand $v02, $v02, $v24
    vand $v06, $v06, $v24
    vand $v10, $v10, $v24
    vand $v14, $v14, $v24
    vmudh $v00, $v00, $v22
    vmudh $v01, $v01, $v22
    vmudh $v02, $v02, $v22
    vmudh $v03, $v03, $v22
    vmudh $v04, $v04, $v22
    vmudh $v05, $v05, $v22
    vmudh $v06, $v06, $v22
    vmudh $v07, $v07, $v22
    vmudh $v08, $v08, $v22
    vmudh $v09, $v09, $v22
    vmudh $v10, $v10, $v22
    vmudh $v11, $v11, $v22
    vmudh $v12, $v12, $v22
    vmudh $v13, $v13, $v22
    vmudh $v14, $v14, $v22
    vmudh $v15, $v15, $v22
    lqv $v29, 0, 176, t9
    vmudh $v30, $v00, $v28.e0
    vmadh $v30, $v01, $v28.e1
    vmadh $v30, $v02, $v28.e2
    vmadh $v30, $v03, $v28.e3
    vmadh $v30, $v04, $v28.e4
    vmadh $v30, $v05, $v28.e5
    vmadh $v30, $v06, $v28.e6
    vmadh $v30, $v07, $v28.e7
    lqv $v28, 0, 192, t9
    vmadh $v30, $v08, $v29.e0
    vmadh $v30, $v09, $v29.e1
    vmadh $v30, $v10, $v29.e2
    vmadh $v30, $v11, $v29.e3
    vmadh $v30, $v12, $v29.e4
    vmadh $v30, $v13, $v29.e5
    vmadh $v30, $v14, $v29.e6
    vmadh $v30, $v15, $v29.e7
    vsar $v30, COP2_ACC_MD
    vsar $v31, COP2_ACC_HI
    vaddc $v20, $v20, $v30
    vadd $v21, $v21, $v31
    lqv $v16, 0, 384, t8
    lqv $v17, 0, 400, t8
    lqv $v18, 0, 416, t8
    lqv $v19, 0, 432, t8
    lqv $v22, 0, 560, t8
    vand $v00, $v16, $v24
    vand $v04, $v17, $v24
    vand $v08, $v18, $v24
    vand $v12, $v19, $v24
    vmudl $v01, $v16, $v25
    vmudl $v05, $v17, $v25
    vmudl $v09, $v18, $v25
    vmudl $v13, $v19, $v25
    vmudl $v02, $v16, $v26
    vmudl $v06, $v17, $v26
    vmudl $v10, $v18, $v26
    vmudl $v14, $v19, $v26
    vand $v01, $v01, $v24
    vand $v05, $v05, $v24
    vand $v09, $v09, $v24
    vand $v13, $v13, $v24
    vmudl $v03, $v16, $v27
    vmudl $v07, $v17, $v27
    vmudl $v11, $v18, $v27
    vmudl $v15, $v19, $v27
    vand $v02, $v02, $v24
    vand $v06, $v06, $v24
    vand $v10, $v10, $v24
    vand $v14, $v14, $v24
    vmudh $v00, $v00, $v22
    vmudh $v01, $v01, $v22
    vmudh $v02, $v02, $v22
    vmudh $v03, $v03, $v22
    vmudh $v04, $v04, $v22
    vmudh $v05, $v05, $v22
    vmudh $v06, $v06, $v22
    vmudh $v07, $v07, $v22
    vmudh $v08, $v08, $v22
    vmudh $v09, $v09, $v22
    vmudh $v10, $v10, $v22
    vmudh $v11, $v11, $v22
    vmudh $v12, $v12, $v22
    vmudh $v13, $v13, $v22
    vmudh $v14, $v14, $v22
    vmudh $v15, $v15, $v22
    lqv $v29, 0, 208, t9
    vmudh $v30, $v00, $v28.e0
    vmadh $v30, $v01, $v28.e1
    vmadh $v30, $v02, $v28.e2
    vmadh $v30, $v03, $v28.e3
    vmadh $v30, $v04, $v28.e4
    vmadh $v30, $v05, $v28.e5
    vmadh $v30, $v06, $v28.e6
    vmadh $v30, $v07, $v28.e7
    lqv $v28, 0, 224, t9
    vmadh $v30, $v08, $v29.e0
    vmadh $v30, $v09, $v29.e1
    vmadh $v30, $v10, $v29.e2
    vmadh $v30, $v11, $v29.e3
    vmadh $v30, $v12, $v29.e4
    vmadh $v30, $v13, $v29.e5
    vmadh $v30, $v14, $v29.e6
    vmadh $v30, $v15, $v29.e7
    vsar $v30, COP2_ACC_MD
    vsar $v31, COP2_ACC_HI
    vaddc $v20, $v20, $v30
    vadd $v21, $v21, $v31
    lqv $v16, 0, 448, t8
    lqv $v17, 0, 464, t8
    lqv $v18, 0, 480, t8
    lqv $v19, 0, 496, t8
    vand $v00, $v16, $v24
    vand $v04, $v17, $v24
    vand $v08, $v18, $v24
    vand $v12, $v19, $v24
    vmudl $v01, $v16, $v25
    vmudl $v05, $v17, $v25
    vmudl $v09, $v18, $v25
    vmudl $v13, $v19, $v25
    vmudl $v02, $v16, $v26
    vmudl $v06, $v17, $v26
    vmudl $v10, $v18, $v26
    vmudl $v14, $v19, $v26
    vand $v01, $v01, $v24
    vand $v05, $v05, $v24
    vand $v09, $v09, $v24
    vand $v13, $v13, $v24
    vmudl $v03, $v16, $v27
    vmudl $v07, $v17, $v27
    vmudl $v11, $v18, $v27
    vmudl $v15, $v19, $v27
    vand $v02, $v02, $v24
    vand $v06, $v06, $v24
    vand $v10, $v10, $v24
    vand $v14, $v14, $v24
    vmudh $v00, $v00, $v22
    vmudh $v01, $v01, $v22
    vmudh $v02, $v02, $v22
    vmudh $v03, $v03, $v22
    vmudh $v04, $v04, $v22
    vmudh $v05, $v05, $v22
    vmudh $v06, $v06, $v22
    vmudh $v07, $v07, $v22
    vmudh $v08, $v08, $v22
    vmudh $v09, $v09, $v22
    vmudh $v10, $v10, $v22
    vmudh $v11, $v11, $v22
    vmudh $v12, $v12, $v22
    vmudh $v13, $v13, $v22
    vmudh $v14, $v14, $v22
    vmudh $v15, $v15, $v22
    lqv $v29, 0, 240, t9
    vmudh $v30, $v00, $v28.e0
    vmadh $v30, $v01, $v28.e1
    vmadh $v30, $v02, $v28.e2
    vmadh $v30, $v03, $v28.e3
    vmadh $v30, $v04, $v28.e4
    vmadh $v30, $v05, $v28.e5
    vmadh $v30, $v06, $v28.e6
    vmadh $v30, $v07, $v28.e7
    vmadh $v30, $v08, $v29.e0
    vmadh $v30, $v09, $v29.e1
    vmadh $v30, $v10, $v29.e2
    vmadh $v30, $v11, $v29.e3
    vmadh $v30, $v12, $v29.e4
    vmadh $v30, $v13, $v29.e5
    vmadh $v30, $v14, $v29.e6
    vmadh $v30, $v15, $v29.e7
    vsar $v30, COP2_ACC_MD
    vsar $v31, COP2_ACC_HI
    vaddc $v20, $v20, $v30
    vadd $v21, $v21, $v31
    addiu s1, s1, -1
    bgtz s1, .Lrep
    nop
    # LOOP_END
    sqv $v21, 0, 512, zero
    sqv $v20, 0, 528, zero
    vsar $v29, COP2_ACC_LO
    sqv $v29, 0, 544, zero
    mtc0 zero, COP0_SEMAPHORE
    break
    nop

.data
.align 3
.word 0, 0
