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
    lhu t0, 0(t8)
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 2(t8)
    vmrg $v00, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmrg $v00, $v23, $v00
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 4(t8)
    vmrg $v01, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    lqv $v29, 0, 16, t9
    vmudh $v30, $v00, $v28.e0
    vmrg $v01, $v23, $v01
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 6(t8)
    vmrg $v02, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v01, $v28.e1
    vmrg $v02, $v23, $v02
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 8(t8)
    vmrg $v03, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v02, $v28.e2
    vmrg $v03, $v23, $v03
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 10(t8)
    vmrg $v04, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v03, $v28.e3
    vmrg $v04, $v23, $v04
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 12(t8)
    vmrg $v05, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v04, $v28.e4
    vmrg $v05, $v23, $v05
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 14(t8)
    vmrg $v06, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v05, $v28.e5
    vmrg $v06, $v23, $v06
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 16(t8)
    vmrg $v07, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v06, $v28.e6
    vmrg $v07, $v23, $v07
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 18(t8)
    vmrg $v00, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v07, $v28.e7
    vmrg $v00, $v23, $v00
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 20(t8)
    vmrg $v01, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    lqv $v28, 0, 32, t9
    vmadh $v30, $v00, $v29.e0
    vmrg $v01, $v23, $v01
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 22(t8)
    vmrg $v02, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v01, $v29.e1
    vmrg $v02, $v23, $v02
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 24(t8)
    vmrg $v03, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v02, $v29.e2
    vmrg $v03, $v23, $v03
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 26(t8)
    vmrg $v04, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v03, $v29.e3
    vmrg $v04, $v23, $v04
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 28(t8)
    vmrg $v05, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v04, $v29.e4
    vmrg $v05, $v23, $v05
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 30(t8)
    vmrg $v06, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v05, $v29.e5
    vmrg $v06, $v23, $v06
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 32(t8)
    vmrg $v07, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v06, $v29.e6
    vmrg $v07, $v23, $v07
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 34(t8)
    vmrg $v00, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v07, $v29.e7
    vmrg $v00, $v23, $v00
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 36(t8)
    vmrg $v01, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    lqv $v29, 0, 48, t9
    vmadh $v30, $v00, $v28.e0
    vmrg $v01, $v23, $v01
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 38(t8)
    vmrg $v02, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v01, $v28.e1
    vmrg $v02, $v23, $v02
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 40(t8)
    vmrg $v03, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v02, $v28.e2
    vmrg $v03, $v23, $v03
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 42(t8)
    vmrg $v04, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v03, $v28.e3
    vmrg $v04, $v23, $v04
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 44(t8)
    vmrg $v05, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v04, $v28.e4
    vmrg $v05, $v23, $v05
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 46(t8)
    vmrg $v06, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v05, $v28.e5
    vmrg $v06, $v23, $v06
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 48(t8)
    vmrg $v07, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v06, $v28.e6
    vmrg $v07, $v23, $v07
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 50(t8)
    vmrg $v00, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v07, $v28.e7
    vmrg $v00, $v23, $v00
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 52(t8)
    vmrg $v01, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    lqv $v28, 0, 64, t9
    vmadh $v30, $v00, $v29.e0
    vmrg $v01, $v23, $v01
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 54(t8)
    vmrg $v02, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v01, $v29.e1
    vmrg $v02, $v23, $v02
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 56(t8)
    vmrg $v03, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v02, $v29.e2
    vmrg $v03, $v23, $v03
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 58(t8)
    vmrg $v04, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v03, $v29.e3
    vmrg $v04, $v23, $v04
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 60(t8)
    vmrg $v05, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v04, $v29.e4
    vmrg $v05, $v23, $v05
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 62(t8)
    vmrg $v06, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v05, $v29.e5
    vmrg $v06, $v23, $v06
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 64(t8)
    vmrg $v07, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v06, $v29.e6
    vmrg $v07, $v23, $v07
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 66(t8)
    vmrg $v00, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v07, $v29.e7
    vmrg $v00, $v23, $v00
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 68(t8)
    vmrg $v01, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    lqv $v29, 0, 80, t9
    vmadh $v30, $v00, $v28.e0
    vmrg $v01, $v23, $v01
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 70(t8)
    vmrg $v02, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v01, $v28.e1
    vmrg $v02, $v23, $v02
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 72(t8)
    vmrg $v03, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v02, $v28.e2
    vmrg $v03, $v23, $v03
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 74(t8)
    vmrg $v04, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v03, $v28.e3
    vmrg $v04, $v23, $v04
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 76(t8)
    vmrg $v05, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v04, $v28.e4
    vmrg $v05, $v23, $v05
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 78(t8)
    vmrg $v06, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v05, $v28.e5
    vmrg $v06, $v23, $v06
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 80(t8)
    vmrg $v07, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v06, $v28.e6
    vmrg $v07, $v23, $v07
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 82(t8)
    vmrg $v00, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v07, $v28.e7
    vmrg $v00, $v23, $v00
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 84(t8)
    vmrg $v01, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    lqv $v28, 0, 96, t9
    vmadh $v30, $v00, $v29.e0
    vmrg $v01, $v23, $v01
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 86(t8)
    vmrg $v02, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v01, $v29.e1
    vmrg $v02, $v23, $v02
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 88(t8)
    vmrg $v03, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v02, $v29.e2
    vmrg $v03, $v23, $v03
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 90(t8)
    vmrg $v04, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v03, $v29.e3
    vmrg $v04, $v23, $v04
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 92(t8)
    vmrg $v05, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v04, $v29.e4
    vmrg $v05, $v23, $v05
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 94(t8)
    vmrg $v06, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v05, $v29.e5
    vmrg $v06, $v23, $v06
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 96(t8)
    vmrg $v07, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v06, $v29.e6
    vmrg $v07, $v23, $v07
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 98(t8)
    vmrg $v00, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v07, $v29.e7
    vmrg $v00, $v23, $v00
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 100(t8)
    vmrg $v01, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    lqv $v29, 0, 112, t9
    vmadh $v30, $v00, $v28.e0
    vmrg $v01, $v23, $v01
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 102(t8)
    vmrg $v02, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v01, $v28.e1
    vmrg $v02, $v23, $v02
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 104(t8)
    vmrg $v03, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v02, $v28.e2
    vmrg $v03, $v23, $v03
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 106(t8)
    vmrg $v04, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v03, $v28.e3
    vmrg $v04, $v23, $v04
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 108(t8)
    vmrg $v05, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v04, $v28.e4
    vmrg $v05, $v23, $v05
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 110(t8)
    vmrg $v06, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v05, $v28.e5
    vmrg $v06, $v23, $v06
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 112(t8)
    vmrg $v07, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v06, $v28.e6
    vmrg $v07, $v23, $v07
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 114(t8)
    vmrg $v00, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v07, $v28.e7
    vmrg $v00, $v23, $v00
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 116(t8)
    vmrg $v01, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    lqv $v28, 0, 128, t9
    vmadh $v30, $v00, $v29.e0
    vmrg $v01, $v23, $v01
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 118(t8)
    vmrg $v02, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v01, $v29.e1
    vmrg $v02, $v23, $v02
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 120(t8)
    vmrg $v03, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v02, $v29.e2
    vmrg $v03, $v23, $v03
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 122(t8)
    vmrg $v04, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v03, $v29.e3
    vmrg $v04, $v23, $v04
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 124(t8)
    vmrg $v05, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v04, $v29.e4
    vmrg $v05, $v23, $v05
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 126(t8)
    vmrg $v06, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v05, $v29.e5
    vmrg $v06, $v23, $v06
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 128(t8)
    vmrg $v07, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v06, $v29.e6
    vmrg $v07, $v23, $v07
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 130(t8)
    vmrg $v00, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v07, $v29.e7
    vmrg $v00, $v23, $v00
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 132(t8)
    vmrg $v01, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    lqv $v29, 0, 144, t9
    vmadh $v30, $v00, $v28.e0
    vmrg $v01, $v23, $v01
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 134(t8)
    vmrg $v02, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v01, $v28.e1
    vmrg $v02, $v23, $v02
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 136(t8)
    vmrg $v03, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v02, $v28.e2
    vmrg $v03, $v23, $v03
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 138(t8)
    vmrg $v04, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v03, $v28.e3
    vmrg $v04, $v23, $v04
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 140(t8)
    vmrg $v05, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v04, $v28.e4
    vmrg $v05, $v23, $v05
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 142(t8)
    vmrg $v06, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v05, $v28.e5
    vmrg $v06, $v23, $v06
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 144(t8)
    vmrg $v07, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v06, $v28.e6
    vmrg $v07, $v23, $v07
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 146(t8)
    vmrg $v00, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v07, $v28.e7
    vmrg $v00, $v23, $v00
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 148(t8)
    vmrg $v01, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    lqv $v28, 0, 160, t9
    vmadh $v30, $v00, $v29.e0
    vmrg $v01, $v23, $v01
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 150(t8)
    vmrg $v02, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v01, $v29.e1
    vmrg $v02, $v23, $v02
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 152(t8)
    vmrg $v03, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v02, $v29.e2
    vmrg $v03, $v23, $v03
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 154(t8)
    vmrg $v04, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v03, $v29.e3
    vmrg $v04, $v23, $v04
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 156(t8)
    vmrg $v05, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v04, $v29.e4
    vmrg $v05, $v23, $v05
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 158(t8)
    vmrg $v06, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v05, $v29.e5
    vmrg $v06, $v23, $v06
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 160(t8)
    vmrg $v07, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v06, $v29.e6
    vmrg $v07, $v23, $v07
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 162(t8)
    vmrg $v00, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v07, $v29.e7
    vmrg $v00, $v23, $v00
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 164(t8)
    vmrg $v01, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    lqv $v29, 0, 176, t9
    vmadh $v30, $v00, $v28.e0
    vmrg $v01, $v23, $v01
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 166(t8)
    vmrg $v02, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v01, $v28.e1
    vmrg $v02, $v23, $v02
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 168(t8)
    vmrg $v03, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v02, $v28.e2
    vmrg $v03, $v23, $v03
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 170(t8)
    vmrg $v04, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v03, $v28.e3
    vmrg $v04, $v23, $v04
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 172(t8)
    vmrg $v05, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v04, $v28.e4
    vmrg $v05, $v23, $v05
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 174(t8)
    vmrg $v06, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v05, $v28.e5
    vmrg $v06, $v23, $v06
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 176(t8)
    vmrg $v07, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v06, $v28.e6
    vmrg $v07, $v23, $v07
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 178(t8)
    vmrg $v00, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v07, $v28.e7
    vmrg $v00, $v23, $v00
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 180(t8)
    vmrg $v01, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    lqv $v28, 0, 192, t9
    vmadh $v30, $v00, $v29.e0
    vmrg $v01, $v23, $v01
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 182(t8)
    vmrg $v02, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v01, $v29.e1
    vmrg $v02, $v23, $v02
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 184(t8)
    vmrg $v03, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v02, $v29.e2
    vmrg $v03, $v23, $v03
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 186(t8)
    vmrg $v04, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v03, $v29.e3
    vmrg $v04, $v23, $v04
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 188(t8)
    vmrg $v05, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v04, $v29.e4
    vmrg $v05, $v23, $v05
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 190(t8)
    vmrg $v06, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v05, $v29.e5
    vmrg $v06, $v23, $v06
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 192(t8)
    vmrg $v07, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v06, $v29.e6
    vmrg $v07, $v23, $v07
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 194(t8)
    vmrg $v00, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v07, $v29.e7
    vmrg $v00, $v23, $v00
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 196(t8)
    vmrg $v01, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    lqv $v29, 0, 208, t9
    vmadh $v30, $v00, $v28.e0
    vmrg $v01, $v23, $v01
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 198(t8)
    vmrg $v02, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v01, $v28.e1
    vmrg $v02, $v23, $v02
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 200(t8)
    vmrg $v03, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v02, $v28.e2
    vmrg $v03, $v23, $v03
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 202(t8)
    vmrg $v04, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v03, $v28.e3
    vmrg $v04, $v23, $v04
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 204(t8)
    vmrg $v05, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v04, $v28.e4
    vmrg $v05, $v23, $v05
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 206(t8)
    vmrg $v06, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v05, $v28.e5
    vmrg $v06, $v23, $v06
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 208(t8)
    vmrg $v07, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v06, $v28.e6
    vmrg $v07, $v23, $v07
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 210(t8)
    vmrg $v00, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v07, $v28.e7
    vmrg $v00, $v23, $v00
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 212(t8)
    vmrg $v01, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    lqv $v28, 0, 224, t9
    vmadh $v30, $v00, $v29.e0
    vmrg $v01, $v23, $v01
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 214(t8)
    vmrg $v02, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v01, $v29.e1
    vmrg $v02, $v23, $v02
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 216(t8)
    vmrg $v03, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v02, $v29.e2
    vmrg $v03, $v23, $v03
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 218(t8)
    vmrg $v04, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v03, $v29.e3
    vmrg $v04, $v23, $v04
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 220(t8)
    vmrg $v05, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v04, $v29.e4
    vmrg $v05, $v23, $v05
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 222(t8)
    vmrg $v06, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v05, $v29.e5
    vmrg $v06, $v23, $v06
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 224(t8)
    vmrg $v07, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v06, $v29.e6
    vmrg $v07, $v23, $v07
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 226(t8)
    vmrg $v00, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v07, $v29.e7
    vmrg $v00, $v23, $v00
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 228(t8)
    vmrg $v01, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    lqv $v29, 0, 240, t9
    vmadh $v30, $v00, $v28.e0
    vmrg $v01, $v23, $v01
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 230(t8)
    vmrg $v02, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v01, $v28.e1
    vmrg $v02, $v23, $v02
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 232(t8)
    vmrg $v03, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v02, $v28.e2
    vmrg $v03, $v23, $v03
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 234(t8)
    vmrg $v04, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v03, $v28.e3
    vmrg $v04, $v23, $v04
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 236(t8)
    vmrg $v05, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v04, $v28.e4
    vmrg $v05, $v23, $v05
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 238(t8)
    vmrg $v06, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v05, $v28.e5
    vmrg $v06, $v23, $v06
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 240(t8)
    vmrg $v07, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v06, $v28.e6
    vmrg $v07, $v23, $v07
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 242(t8)
    vmrg $v00, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v07, $v28.e7
    vmrg $v00, $v23, $v00
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 244(t8)
    vmrg $v01, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v00, $v29.e0
    vmrg $v01, $v23, $v01
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 246(t8)
    vmrg $v02, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v01, $v29.e1
    vmrg $v02, $v23, $v02
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 248(t8)
    vmrg $v03, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v02, $v29.e2
    vmrg $v03, $v23, $v03
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 250(t8)
    vmrg $v04, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v03, $v29.e3
    vmrg $v04, $v23, $v04
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    lhu t0, 252(t8)
    vmrg $v05, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v04, $v29.e4
    vmrg $v05, $v23, $v05
    ctc2 t0, COP2_CTRL_VCC
    srl t2, t0, 8
    lhu t1, 254(t8)
    vmrg $v06, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v05, $v29.e5
    vmrg $v06, $v23, $v06
    ctc2 t1, COP2_CTRL_VCC
    srl t2, t1, 8
    vmrg $v07, $v22, $v20.e0
    ctc2 t2, COP2_CTRL_VCC
    vmadh $v30, $v06, $v29.e6
    vmrg $v07, $v23, $v07
    vmadh $v30, $v07, $v29.e7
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
