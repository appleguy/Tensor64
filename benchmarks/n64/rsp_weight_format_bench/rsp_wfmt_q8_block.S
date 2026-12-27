#include <rsp.inc>

.set noreorder
.text
.globl _start

#include "rsp_q8_dot.inc"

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
