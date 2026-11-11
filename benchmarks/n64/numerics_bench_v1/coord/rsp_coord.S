#include <rsp.inc>
.set noreorder
.text
.globl _start
_start:
    addiu t0, zero, SP_WSTATUS_SET_SIG2
    mtc0 t0, COP0_SP_STATUS
1:
    mfc0 t1, COP0_SP_STATUS
    andi t1, t1, SP_STATUS_SIG0
    beq t1, zero, 1b
    nop
    addiu t0, zero, SP_WSTATUS_SET_SIG1
    mtc0 t0, COP0_SP_STATUS
    break
    nop

.data
.word 0
