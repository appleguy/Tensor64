#include <rsp.inc>
#include "../rsp_weight_format_bench/rsp_q8_dot.inc"

.set noreorder
.text
.globl _start
_start:                         /* PC 0: K blocks 0–7 */
    b .Ltile
    addiu t0, zero, 0
                               /* PC 8: K blocks 8–15 */
    b .Ltile
    addiu t0, zero, 512
                               /* PC 16: K blocks 16–23 */
    b .Ltile
    addiu t0, zero, 1024
.Ltile:
    addiu t1, zero, 1536
    addiu t2, zero, 3584
    addiu t3, zero, 8
.Lblock:
    dot_octet  0,   0, vmudh
    dot_octet 16,  64, vmadh
    dot_octet 32, 128, vmadh
    dot_octet 48, 192, vmadh
    vsar $v31, COP2_ACC_HI
    vsar $v30, COP2_ACC_MD
    sqv $v31, 0, 0, t2
    sqv $v30, 0, 16, t2
    addiu t0, t0, 64
    addiu t1, t1, 256
    addiu t3, t3, -1
    bgtz t3, .Lblock
    addiu t2, t2, 32
    mtc0 zero, COP0_SEMAPHORE
    break
    nop

.data
.align 3
.word 0, 0
