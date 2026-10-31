#include <rsp.inc>
.set noreorder
.set at
.text
.globl _start
_start:
    addiu t1, zero, 0
    addiu t2, zero, 0
    addiu t3, zero, 0
    addiu t4, zero, 0
    addiu t0, zero, 512
.Lloop:
    addiu t1, t1, 1
    addiu t2, t2, 1
    addiu t3, t3, 1
    addiu t4, t4, 1
    addiu t0, t0, -1
    bnez t0, .Lloop
    nop
    break
    nop
.data
.word 0
