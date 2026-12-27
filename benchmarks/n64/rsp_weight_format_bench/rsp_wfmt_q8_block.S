#include <rsp.inc>

.set noreorder
.text
.globl _start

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

_start:
    lw t3, 0(zero)          /* Host supplies 1–8 blocks. */
    addiu t0, zero, 16      /* Block: 64 B activations, then 256 B weights. */
    addiu t1, zero, 80
    addiu t2, zero, 2576    /* Output: 16 B high, then 16 B middle per block. */
.Lblock:
    dot_octet  0,   0, vmudh
    dot_octet 16,  64, vmadh
    dot_octet 32, 128, vmadh
    dot_octet 48, 192, vmadh
    vsar $v31, COP2_ACC_HI
    vsar $v30, COP2_ACC_MD
    sqv $v31, 0, 0, t2
    sqv $v30, 0, 16, t2
    addiu t0, t0, 320
    addiu t1, t1, 320
    addiu t3, t3, -1
    bgtz t3, .Lblock
    addiu t2, t2, 32
    mtc0 zero, COP0_SEMAPHORE
    break
    nop

.data
.align 3
.word 0, 0
