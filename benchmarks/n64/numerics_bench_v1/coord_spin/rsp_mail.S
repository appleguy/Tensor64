#include <rsp.inc>
.set noreorder
.text
.globl _start
_start:
    addiu t0, zero, SP_WSTATUS_SET_SIG2
    mtc0 t0, COP0_SP_STATUS
1:  lw t1, 0(zero)
    beq t1, zero, 1b
    nop
    addiu t1, zero, 1
    sw t1, 4(zero)
    break
    nop
.data
.word 0
