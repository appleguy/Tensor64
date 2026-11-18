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
    lqv $v20, 0, 0, t7
    luv $v16, 0, 0, t8
    luv $v17, 0, 8, t8
    luv $v18, 0, 16, t8
    lbu t0, 256(t8)
    luv $v19, 0, 24, t8
    vand $v00, $v16, $v23.e0
    vand $v01, $v16, $v23.e1
    vand $v02, $v16, $v23.e2
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 257(t8)
    lqv $v29, 0, 16, t9
    vmudh $v30, $v16, $v28.e0
    vmrg $v12, $v22, $v23.e3
    lqv $v21, 0, 16, t7
    vmadh $v30, $v12, $v20.e0
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 258(t8)
    vmadh $v30, $v00, $v28.e1
    vmrg $v13, $v22, $v23.e3
    vmadh $v30, $v13, $v20.e1
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 259(t8)
    vmadh $v30, $v01, $v28.e2
    vmrg $v14, $v22, $v23.e3
    vmadh $v30, $v14, $v20.e2
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 260(t8)
    vmadh $v30, $v02, $v28.e3
    vmrg $v15, $v22, $v23.e3
    vmadh $v30, $v15, $v20.e3
    luv $v16, 0, 32, t8
    vand $v03, $v17, $v23.e0
    vand $v04, $v17, $v23.e1
    vand $v05, $v17, $v23.e2
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 261(t8)
    vmadh $v30, $v17, $v28.e4
    vmrg $v12, $v22, $v23.e3
    vmadh $v30, $v12, $v20.e4
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 262(t8)
    vmadh $v30, $v03, $v28.e5
    vmrg $v13, $v22, $v23.e3
    vmadh $v30, $v13, $v20.e5
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 263(t8)
    vmadh $v30, $v04, $v28.e6
    vmrg $v14, $v22, $v23.e3
    vmadh $v30, $v14, $v20.e6
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 264(t8)
    vmadh $v30, $v05, $v28.e7
    vmrg $v15, $v22, $v23.e3
    vmadh $v30, $v15, $v20.e7
    luv $v17, 0, 40, t8
    vand $v06, $v18, $v23.e0
    vand $v07, $v18, $v23.e1
    vand $v08, $v18, $v23.e2
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 265(t8)
    lqv $v28, 0, 32, t9
    vmadh $v30, $v18, $v29.e0
    vmrg $v12, $v22, $v23.e3
    lqv $v20, 0, 32, t7
    vmadh $v30, $v12, $v21.e0
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 266(t8)
    vmadh $v30, $v06, $v29.e1
    vmrg $v13, $v22, $v23.e3
    vmadh $v30, $v13, $v21.e1
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 267(t8)
    vmadh $v30, $v07, $v29.e2
    vmrg $v14, $v22, $v23.e3
    vmadh $v30, $v14, $v21.e2
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 268(t8)
    vmadh $v30, $v08, $v29.e3
    vmrg $v15, $v22, $v23.e3
    vmadh $v30, $v15, $v21.e3
    luv $v18, 0, 48, t8
    vand $v09, $v19, $v23.e0
    vand $v10, $v19, $v23.e1
    vand $v11, $v19, $v23.e2
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 269(t8)
    vmadh $v30, $v19, $v29.e4
    vmrg $v12, $v22, $v23.e3
    vmadh $v30, $v12, $v21.e4
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 270(t8)
    vmadh $v30, $v09, $v29.e5
    vmrg $v13, $v22, $v23.e3
    vmadh $v30, $v13, $v21.e5
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 271(t8)
    vmadh $v30, $v10, $v29.e6
    vmrg $v14, $v22, $v23.e3
    vmadh $v30, $v14, $v21.e6
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 272(t8)
    vmadh $v30, $v11, $v29.e7
    vmrg $v15, $v22, $v23.e3
    vmadh $v30, $v15, $v21.e7
    luv $v19, 0, 56, t8
    vand $v00, $v16, $v23.e0
    vand $v01, $v16, $v23.e1
    vand $v02, $v16, $v23.e2
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 273(t8)
    lqv $v29, 0, 48, t9
    vmadh $v30, $v16, $v28.e0
    vmrg $v12, $v22, $v23.e3
    lqv $v21, 0, 48, t7
    vmadh $v30, $v12, $v20.e0
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 274(t8)
    vmadh $v30, $v00, $v28.e1
    vmrg $v13, $v22, $v23.e3
    vmadh $v30, $v13, $v20.e1
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 275(t8)
    vmadh $v30, $v01, $v28.e2
    vmrg $v14, $v22, $v23.e3
    vmadh $v30, $v14, $v20.e2
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 276(t8)
    vmadh $v30, $v02, $v28.e3
    vmrg $v15, $v22, $v23.e3
    vmadh $v30, $v15, $v20.e3
    luv $v16, 0, 64, t8
    vand $v03, $v17, $v23.e0
    vand $v04, $v17, $v23.e1
    vand $v05, $v17, $v23.e2
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 277(t8)
    vmadh $v30, $v17, $v28.e4
    vmrg $v12, $v22, $v23.e3
    vmadh $v30, $v12, $v20.e4
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 278(t8)
    vmadh $v30, $v03, $v28.e5
    vmrg $v13, $v22, $v23.e3
    vmadh $v30, $v13, $v20.e5
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 279(t8)
    vmadh $v30, $v04, $v28.e6
    vmrg $v14, $v22, $v23.e3
    vmadh $v30, $v14, $v20.e6
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 280(t8)
    vmadh $v30, $v05, $v28.e7
    vmrg $v15, $v22, $v23.e3
    vmadh $v30, $v15, $v20.e7
    luv $v17, 0, 72, t8
    vand $v06, $v18, $v23.e0
    vand $v07, $v18, $v23.e1
    vand $v08, $v18, $v23.e2
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 281(t8)
    lqv $v28, 0, 64, t9
    vmadh $v30, $v18, $v29.e0
    vmrg $v12, $v22, $v23.e3
    lqv $v20, 0, 64, t7
    vmadh $v30, $v12, $v21.e0
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 282(t8)
    vmadh $v30, $v06, $v29.e1
    vmrg $v13, $v22, $v23.e3
    vmadh $v30, $v13, $v21.e1
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 283(t8)
    vmadh $v30, $v07, $v29.e2
    vmrg $v14, $v22, $v23.e3
    vmadh $v30, $v14, $v21.e2
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 284(t8)
    vmadh $v30, $v08, $v29.e3
    vmrg $v15, $v22, $v23.e3
    vmadh $v30, $v15, $v21.e3
    luv $v18, 0, 80, t8
    vand $v09, $v19, $v23.e0
    vand $v10, $v19, $v23.e1
    vand $v11, $v19, $v23.e2
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 285(t8)
    vmadh $v30, $v19, $v29.e4
    vmrg $v12, $v22, $v23.e3
    vmadh $v30, $v12, $v21.e4
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 286(t8)
    vmadh $v30, $v09, $v29.e5
    vmrg $v13, $v22, $v23.e3
    vmadh $v30, $v13, $v21.e5
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 287(t8)
    vmadh $v30, $v10, $v29.e6
    vmrg $v14, $v22, $v23.e3
    vmadh $v30, $v14, $v21.e6
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 288(t8)
    vmadh $v30, $v11, $v29.e7
    vmrg $v15, $v22, $v23.e3
    vmadh $v30, $v15, $v21.e7
    luv $v19, 0, 88, t8
    vand $v00, $v16, $v23.e0
    vand $v01, $v16, $v23.e1
    vand $v02, $v16, $v23.e2
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 289(t8)
    lqv $v29, 0, 80, t9
    vmadh $v30, $v16, $v28.e0
    vmrg $v12, $v22, $v23.e3
    lqv $v21, 0, 80, t7
    vmadh $v30, $v12, $v20.e0
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 290(t8)
    vmadh $v30, $v00, $v28.e1
    vmrg $v13, $v22, $v23.e3
    vmadh $v30, $v13, $v20.e1
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 291(t8)
    vmadh $v30, $v01, $v28.e2
    vmrg $v14, $v22, $v23.e3
    vmadh $v30, $v14, $v20.e2
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 292(t8)
    vmadh $v30, $v02, $v28.e3
    vmrg $v15, $v22, $v23.e3
    vmadh $v30, $v15, $v20.e3
    luv $v16, 0, 96, t8
    vand $v03, $v17, $v23.e0
    vand $v04, $v17, $v23.e1
    vand $v05, $v17, $v23.e2
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 293(t8)
    vmadh $v30, $v17, $v28.e4
    vmrg $v12, $v22, $v23.e3
    vmadh $v30, $v12, $v20.e4
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 294(t8)
    vmadh $v30, $v03, $v28.e5
    vmrg $v13, $v22, $v23.e3
    vmadh $v30, $v13, $v20.e5
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 295(t8)
    vmadh $v30, $v04, $v28.e6
    vmrg $v14, $v22, $v23.e3
    vmadh $v30, $v14, $v20.e6
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 296(t8)
    vmadh $v30, $v05, $v28.e7
    vmrg $v15, $v22, $v23.e3
    vmadh $v30, $v15, $v20.e7
    luv $v17, 0, 104, t8
    vand $v06, $v18, $v23.e0
    vand $v07, $v18, $v23.e1
    vand $v08, $v18, $v23.e2
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 297(t8)
    lqv $v28, 0, 96, t9
    vmadh $v30, $v18, $v29.e0
    vmrg $v12, $v22, $v23.e3
    lqv $v20, 0, 96, t7
    vmadh $v30, $v12, $v21.e0
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 298(t8)
    vmadh $v30, $v06, $v29.e1
    vmrg $v13, $v22, $v23.e3
    vmadh $v30, $v13, $v21.e1
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 299(t8)
    vmadh $v30, $v07, $v29.e2
    vmrg $v14, $v22, $v23.e3
    vmadh $v30, $v14, $v21.e2
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 300(t8)
    vmadh $v30, $v08, $v29.e3
    vmrg $v15, $v22, $v23.e3
    vmadh $v30, $v15, $v21.e3
    luv $v18, 0, 112, t8
    vand $v09, $v19, $v23.e0
    vand $v10, $v19, $v23.e1
    vand $v11, $v19, $v23.e2
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 301(t8)
    vmadh $v30, $v19, $v29.e4
    vmrg $v12, $v22, $v23.e3
    vmadh $v30, $v12, $v21.e4
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 302(t8)
    vmadh $v30, $v09, $v29.e5
    vmrg $v13, $v22, $v23.e3
    vmadh $v30, $v13, $v21.e5
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 303(t8)
    vmadh $v30, $v10, $v29.e6
    vmrg $v14, $v22, $v23.e3
    vmadh $v30, $v14, $v21.e6
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 304(t8)
    vmadh $v30, $v11, $v29.e7
    vmrg $v15, $v22, $v23.e3
    vmadh $v30, $v15, $v21.e7
    luv $v19, 0, 120, t8
    vand $v00, $v16, $v23.e0
    vand $v01, $v16, $v23.e1
    vand $v02, $v16, $v23.e2
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 305(t8)
    lqv $v29, 0, 112, t9
    vmadh $v30, $v16, $v28.e0
    vmrg $v12, $v22, $v23.e3
    lqv $v21, 0, 112, t7
    vmadh $v30, $v12, $v20.e0
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 306(t8)
    vmadh $v30, $v00, $v28.e1
    vmrg $v13, $v22, $v23.e3
    vmadh $v30, $v13, $v20.e1
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 307(t8)
    vmadh $v30, $v01, $v28.e2
    vmrg $v14, $v22, $v23.e3
    vmadh $v30, $v14, $v20.e2
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 308(t8)
    vmadh $v30, $v02, $v28.e3
    vmrg $v15, $v22, $v23.e3
    vmadh $v30, $v15, $v20.e3
    luv $v16, 0, 128, t8
    vand $v03, $v17, $v23.e0
    vand $v04, $v17, $v23.e1
    vand $v05, $v17, $v23.e2
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 309(t8)
    vmadh $v30, $v17, $v28.e4
    vmrg $v12, $v22, $v23.e3
    vmadh $v30, $v12, $v20.e4
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 310(t8)
    vmadh $v30, $v03, $v28.e5
    vmrg $v13, $v22, $v23.e3
    vmadh $v30, $v13, $v20.e5
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 311(t8)
    vmadh $v30, $v04, $v28.e6
    vmrg $v14, $v22, $v23.e3
    vmadh $v30, $v14, $v20.e6
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 312(t8)
    vmadh $v30, $v05, $v28.e7
    vmrg $v15, $v22, $v23.e3
    vmadh $v30, $v15, $v20.e7
    luv $v17, 0, 136, t8
    vand $v06, $v18, $v23.e0
    vand $v07, $v18, $v23.e1
    vand $v08, $v18, $v23.e2
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 313(t8)
    lqv $v28, 0, 128, t9
    vmadh $v30, $v18, $v29.e0
    vmrg $v12, $v22, $v23.e3
    lqv $v20, 0, 128, t7
    vmadh $v30, $v12, $v21.e0
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 314(t8)
    vmadh $v30, $v06, $v29.e1
    vmrg $v13, $v22, $v23.e3
    vmadh $v30, $v13, $v21.e1
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 315(t8)
    vmadh $v30, $v07, $v29.e2
    vmrg $v14, $v22, $v23.e3
    vmadh $v30, $v14, $v21.e2
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 316(t8)
    vmadh $v30, $v08, $v29.e3
    vmrg $v15, $v22, $v23.e3
    vmadh $v30, $v15, $v21.e3
    luv $v18, 0, 144, t8
    vand $v09, $v19, $v23.e0
    vand $v10, $v19, $v23.e1
    vand $v11, $v19, $v23.e2
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 317(t8)
    vmadh $v30, $v19, $v29.e4
    vmrg $v12, $v22, $v23.e3
    vmadh $v30, $v12, $v21.e4
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 318(t8)
    vmadh $v30, $v09, $v29.e5
    vmrg $v13, $v22, $v23.e3
    vmadh $v30, $v13, $v21.e5
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 319(t8)
    vmadh $v30, $v10, $v29.e6
    vmrg $v14, $v22, $v23.e3
    vmadh $v30, $v14, $v21.e6
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 320(t8)
    vmadh $v30, $v11, $v29.e7
    vmrg $v15, $v22, $v23.e3
    vmadh $v30, $v15, $v21.e7
    luv $v19, 0, 152, t8
    vand $v00, $v16, $v23.e0
    vand $v01, $v16, $v23.e1
    vand $v02, $v16, $v23.e2
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 321(t8)
    lqv $v29, 0, 144, t9
    vmadh $v30, $v16, $v28.e0
    vmrg $v12, $v22, $v23.e3
    lqv $v21, 0, 144, t7
    vmadh $v30, $v12, $v20.e0
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 322(t8)
    vmadh $v30, $v00, $v28.e1
    vmrg $v13, $v22, $v23.e3
    vmadh $v30, $v13, $v20.e1
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 323(t8)
    vmadh $v30, $v01, $v28.e2
    vmrg $v14, $v22, $v23.e3
    vmadh $v30, $v14, $v20.e2
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 324(t8)
    vmadh $v30, $v02, $v28.e3
    vmrg $v15, $v22, $v23.e3
    vmadh $v30, $v15, $v20.e3
    luv $v16, 0, 160, t8
    vand $v03, $v17, $v23.e0
    vand $v04, $v17, $v23.e1
    vand $v05, $v17, $v23.e2
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 325(t8)
    vmadh $v30, $v17, $v28.e4
    vmrg $v12, $v22, $v23.e3
    vmadh $v30, $v12, $v20.e4
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 326(t8)
    vmadh $v30, $v03, $v28.e5
    vmrg $v13, $v22, $v23.e3
    vmadh $v30, $v13, $v20.e5
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 327(t8)
    vmadh $v30, $v04, $v28.e6
    vmrg $v14, $v22, $v23.e3
    vmadh $v30, $v14, $v20.e6
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 328(t8)
    vmadh $v30, $v05, $v28.e7
    vmrg $v15, $v22, $v23.e3
    vmadh $v30, $v15, $v20.e7
    luv $v17, 0, 168, t8
    vand $v06, $v18, $v23.e0
    vand $v07, $v18, $v23.e1
    vand $v08, $v18, $v23.e2
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 329(t8)
    lqv $v28, 0, 160, t9
    vmadh $v30, $v18, $v29.e0
    vmrg $v12, $v22, $v23.e3
    lqv $v20, 0, 160, t7
    vmadh $v30, $v12, $v21.e0
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 330(t8)
    vmadh $v30, $v06, $v29.e1
    vmrg $v13, $v22, $v23.e3
    vmadh $v30, $v13, $v21.e1
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 331(t8)
    vmadh $v30, $v07, $v29.e2
    vmrg $v14, $v22, $v23.e3
    vmadh $v30, $v14, $v21.e2
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 332(t8)
    vmadh $v30, $v08, $v29.e3
    vmrg $v15, $v22, $v23.e3
    vmadh $v30, $v15, $v21.e3
    luv $v18, 0, 176, t8
    vand $v09, $v19, $v23.e0
    vand $v10, $v19, $v23.e1
    vand $v11, $v19, $v23.e2
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 333(t8)
    vmadh $v30, $v19, $v29.e4
    vmrg $v12, $v22, $v23.e3
    vmadh $v30, $v12, $v21.e4
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 334(t8)
    vmadh $v30, $v09, $v29.e5
    vmrg $v13, $v22, $v23.e3
    vmadh $v30, $v13, $v21.e5
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 335(t8)
    vmadh $v30, $v10, $v29.e6
    vmrg $v14, $v22, $v23.e3
    vmadh $v30, $v14, $v21.e6
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 336(t8)
    vmadh $v30, $v11, $v29.e7
    vmrg $v15, $v22, $v23.e3
    vmadh $v30, $v15, $v21.e7
    luv $v19, 0, 184, t8
    vand $v00, $v16, $v23.e0
    vand $v01, $v16, $v23.e1
    vand $v02, $v16, $v23.e2
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 337(t8)
    lqv $v29, 0, 176, t9
    vmadh $v30, $v16, $v28.e0
    vmrg $v12, $v22, $v23.e3
    lqv $v21, 0, 176, t7
    vmadh $v30, $v12, $v20.e0
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 338(t8)
    vmadh $v30, $v00, $v28.e1
    vmrg $v13, $v22, $v23.e3
    vmadh $v30, $v13, $v20.e1
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 339(t8)
    vmadh $v30, $v01, $v28.e2
    vmrg $v14, $v22, $v23.e3
    vmadh $v30, $v14, $v20.e2
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 340(t8)
    vmadh $v30, $v02, $v28.e3
    vmrg $v15, $v22, $v23.e3
    vmadh $v30, $v15, $v20.e3
    luv $v16, 0, 192, t8
    vand $v03, $v17, $v23.e0
    vand $v04, $v17, $v23.e1
    vand $v05, $v17, $v23.e2
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 341(t8)
    vmadh $v30, $v17, $v28.e4
    vmrg $v12, $v22, $v23.e3
    vmadh $v30, $v12, $v20.e4
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 342(t8)
    vmadh $v30, $v03, $v28.e5
    vmrg $v13, $v22, $v23.e3
    vmadh $v30, $v13, $v20.e5
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 343(t8)
    vmadh $v30, $v04, $v28.e6
    vmrg $v14, $v22, $v23.e3
    vmadh $v30, $v14, $v20.e6
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 344(t8)
    vmadh $v30, $v05, $v28.e7
    vmrg $v15, $v22, $v23.e3
    vmadh $v30, $v15, $v20.e7
    luv $v17, 0, 200, t8
    vand $v06, $v18, $v23.e0
    vand $v07, $v18, $v23.e1
    vand $v08, $v18, $v23.e2
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 345(t8)
    lqv $v28, 0, 192, t9
    vmadh $v30, $v18, $v29.e0
    vmrg $v12, $v22, $v23.e3
    lqv $v20, 0, 192, t7
    vmadh $v30, $v12, $v21.e0
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 346(t8)
    vmadh $v30, $v06, $v29.e1
    vmrg $v13, $v22, $v23.e3
    vmadh $v30, $v13, $v21.e1
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 347(t8)
    vmadh $v30, $v07, $v29.e2
    vmrg $v14, $v22, $v23.e3
    vmadh $v30, $v14, $v21.e2
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 348(t8)
    vmadh $v30, $v08, $v29.e3
    vmrg $v15, $v22, $v23.e3
    vmadh $v30, $v15, $v21.e3
    luv $v18, 0, 208, t8
    vand $v09, $v19, $v23.e0
    vand $v10, $v19, $v23.e1
    vand $v11, $v19, $v23.e2
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 349(t8)
    vmadh $v30, $v19, $v29.e4
    vmrg $v12, $v22, $v23.e3
    vmadh $v30, $v12, $v21.e4
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 350(t8)
    vmadh $v30, $v09, $v29.e5
    vmrg $v13, $v22, $v23.e3
    vmadh $v30, $v13, $v21.e5
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 351(t8)
    vmadh $v30, $v10, $v29.e6
    vmrg $v14, $v22, $v23.e3
    vmadh $v30, $v14, $v21.e6
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 352(t8)
    vmadh $v30, $v11, $v29.e7
    vmrg $v15, $v22, $v23.e3
    vmadh $v30, $v15, $v21.e7
    luv $v19, 0, 216, t8
    vand $v00, $v16, $v23.e0
    vand $v01, $v16, $v23.e1
    vand $v02, $v16, $v23.e2
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 353(t8)
    lqv $v29, 0, 208, t9
    vmadh $v30, $v16, $v28.e0
    vmrg $v12, $v22, $v23.e3
    lqv $v21, 0, 208, t7
    vmadh $v30, $v12, $v20.e0
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 354(t8)
    vmadh $v30, $v00, $v28.e1
    vmrg $v13, $v22, $v23.e3
    vmadh $v30, $v13, $v20.e1
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 355(t8)
    vmadh $v30, $v01, $v28.e2
    vmrg $v14, $v22, $v23.e3
    vmadh $v30, $v14, $v20.e2
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 356(t8)
    vmadh $v30, $v02, $v28.e3
    vmrg $v15, $v22, $v23.e3
    vmadh $v30, $v15, $v20.e3
    luv $v16, 0, 224, t8
    vand $v03, $v17, $v23.e0
    vand $v04, $v17, $v23.e1
    vand $v05, $v17, $v23.e2
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 357(t8)
    vmadh $v30, $v17, $v28.e4
    vmrg $v12, $v22, $v23.e3
    vmadh $v30, $v12, $v20.e4
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 358(t8)
    vmadh $v30, $v03, $v28.e5
    vmrg $v13, $v22, $v23.e3
    vmadh $v30, $v13, $v20.e5
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 359(t8)
    vmadh $v30, $v04, $v28.e6
    vmrg $v14, $v22, $v23.e3
    vmadh $v30, $v14, $v20.e6
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 360(t8)
    vmadh $v30, $v05, $v28.e7
    vmrg $v15, $v22, $v23.e3
    vmadh $v30, $v15, $v20.e7
    luv $v17, 0, 232, t8
    vand $v06, $v18, $v23.e0
    vand $v07, $v18, $v23.e1
    vand $v08, $v18, $v23.e2
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 361(t8)
    lqv $v28, 0, 224, t9
    vmadh $v30, $v18, $v29.e0
    vmrg $v12, $v22, $v23.e3
    lqv $v20, 0, 224, t7
    vmadh $v30, $v12, $v21.e0
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 362(t8)
    vmadh $v30, $v06, $v29.e1
    vmrg $v13, $v22, $v23.e3
    vmadh $v30, $v13, $v21.e1
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 363(t8)
    vmadh $v30, $v07, $v29.e2
    vmrg $v14, $v22, $v23.e3
    vmadh $v30, $v14, $v21.e2
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 364(t8)
    vmadh $v30, $v08, $v29.e3
    vmrg $v15, $v22, $v23.e3
    vmadh $v30, $v15, $v21.e3
    luv $v18, 0, 240, t8
    vand $v09, $v19, $v23.e0
    vand $v10, $v19, $v23.e1
    vand $v11, $v19, $v23.e2
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 365(t8)
    vmadh $v30, $v19, $v29.e4
    vmrg $v12, $v22, $v23.e3
    vmadh $v30, $v12, $v21.e4
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 366(t8)
    vmadh $v30, $v09, $v29.e5
    vmrg $v13, $v22, $v23.e3
    vmadh $v30, $v13, $v21.e5
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 367(t8)
    vmadh $v30, $v10, $v29.e6
    vmrg $v14, $v22, $v23.e3
    vmadh $v30, $v14, $v21.e6
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 368(t8)
    vmadh $v30, $v11, $v29.e7
    vmrg $v15, $v22, $v23.e3
    vmadh $v30, $v15, $v21.e7
    luv $v19, 0, 248, t8
    vand $v00, $v16, $v23.e0
    vand $v01, $v16, $v23.e1
    vand $v02, $v16, $v23.e2
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 369(t8)
    lqv $v29, 0, 240, t9
    vmadh $v30, $v16, $v28.e0
    vmrg $v12, $v22, $v23.e3
    lqv $v21, 0, 240, t7
    vmadh $v30, $v12, $v20.e0
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 370(t8)
    vmadh $v30, $v00, $v28.e1
    vmrg $v13, $v22, $v23.e3
    vmadh $v30, $v13, $v20.e1
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 371(t8)
    vmadh $v30, $v01, $v28.e2
    vmrg $v14, $v22, $v23.e3
    vmadh $v30, $v14, $v20.e2
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 372(t8)
    vmadh $v30, $v02, $v28.e3
    vmrg $v15, $v22, $v23.e3
    vmadh $v30, $v15, $v20.e3
    vand $v03, $v17, $v23.e0
    vand $v04, $v17, $v23.e1
    vand $v05, $v17, $v23.e2
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 373(t8)
    vmadh $v30, $v17, $v28.e4
    vmrg $v12, $v22, $v23.e3
    vmadh $v30, $v12, $v20.e4
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 374(t8)
    vmadh $v30, $v03, $v28.e5
    vmrg $v13, $v22, $v23.e3
    vmadh $v30, $v13, $v20.e5
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 375(t8)
    vmadh $v30, $v04, $v28.e6
    vmrg $v14, $v22, $v23.e3
    vmadh $v30, $v14, $v20.e6
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 376(t8)
    vmadh $v30, $v05, $v28.e7
    vmrg $v15, $v22, $v23.e3
    vmadh $v30, $v15, $v20.e7
    vand $v06, $v18, $v23.e0
    vand $v07, $v18, $v23.e1
    vand $v08, $v18, $v23.e2
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 377(t8)
    vmadh $v30, $v18, $v29.e0
    vmrg $v12, $v22, $v23.e3
    vmadh $v30, $v12, $v21.e0
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 378(t8)
    vmadh $v30, $v06, $v29.e1
    vmrg $v13, $v22, $v23.e3
    vmadh $v30, $v13, $v21.e1
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 379(t8)
    vmadh $v30, $v07, $v29.e2
    vmrg $v14, $v22, $v23.e3
    vmadh $v30, $v14, $v21.e2
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 380(t8)
    vmadh $v30, $v08, $v29.e3
    vmrg $v15, $v22, $v23.e3
    vmadh $v30, $v15, $v21.e3
    vand $v09, $v19, $v23.e0
    vand $v10, $v19, $v23.e1
    vand $v11, $v19, $v23.e2
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 381(t8)
    vmadh $v30, $v19, $v29.e4
    vmrg $v12, $v22, $v23.e3
    vmadh $v30, $v12, $v21.e4
    ctc2 t1, COP2_CTRL_VCC
    lbu t0, 382(t8)
    vmadh $v30, $v09, $v29.e5
    vmrg $v13, $v22, $v23.e3
    vmadh $v30, $v13, $v21.e5
    ctc2 t0, COP2_CTRL_VCC
    lbu t1, 383(t8)
    vmadh $v30, $v10, $v29.e6
    vmrg $v14, $v22, $v23.e3
    vmadh $v30, $v14, $v21.e6
    ctc2 t1, COP2_CTRL_VCC
    vmadh $v30, $v11, $v29.e7
    vmrg $v15, $v22, $v23.e3
    vmadh $v30, $v15, $v21.e7
    addiu s1, s1, -1
    bgtz s1, .Lrep
    nop
    # LOOP_END
    vsar $v30, COP2_ACC_MD
    vsar $v31, COP2_ACC_HI
    sqv $v31, 0, 512, zero
    sqv $v30, 0, 528, zero
    vsar $v29, COP2_ACC_LO
    sqv $v29, 0, 544, zero
    mtc0 zero, COP0_SEMAPHORE
    break
    nop

.data
.align 3
.word 0, 0
