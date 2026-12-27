/* Eight output rows per lane group. LPV puts each signed byte in bits 15:8.
 * VMUDH/VMADH leave the signed dot product shifted by 24 in the accumulator. */
.macro dot_octet xoff, woff, first
    lqv $v24, 0, \xoff, t0
    lpv $v00, 0, (\woff + 0), t1
    lpv $v01, 0, (\woff + 8), t1
    lpv $v02, 0, (\woff + 16), t1
    lpv $v03, 0, (\woff + 24), t1
    \first $v30, $v00, $v24.e0
    lpv $v04, 0, (\woff + 32), t1
    vmadh $v30, $v01, $v24.e1
    lpv $v05, 0, (\woff + 40), t1
    vmadh $v30, $v02, $v24.e2
    lpv $v06, 0, (\woff + 48), t1
    vmadh $v30, $v03, $v24.e3
    lpv $v07, 0, (\woff + 56), t1
    vmadh $v30, $v04, $v24.e4
    vmadh $v30, $v05, $v24.e5
    vmadh $v30, $v06, $v24.e6
    vmadh $v30, $v07, $v24.e7
.endm
