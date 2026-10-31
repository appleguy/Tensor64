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
    break
    nop
.data
.word 0
