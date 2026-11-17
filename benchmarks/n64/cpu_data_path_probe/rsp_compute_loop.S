#include <rsp.inc>
# Continuous integer-workload loop for CPU-vs-SP contention without DMA.
# The iteration counter is isolated at DMEM 0x7F0; CPU DMEM rows use 0x000..0x3FF.
.set noreorder
.set at
.data
    .word 0x54363443
.text
.globl _start
_start:
    move s0, zero
    move t1, zero
    addiu t3, zero, 0x123
.Lloop:
    mfc0 t0, COP0_SP_STATUS
    andi t0, t0, 0x80
    bnez t0, .Ldone
    nop
    addiu s0, s0, 1
    addu t2, t1, s0
    xor t1, t2, t3
    addiu t3, t3, 7
    sw s0, 0x7F0(zero)
    j .Lloop
    nop
.Ldone:
    break
    nop
