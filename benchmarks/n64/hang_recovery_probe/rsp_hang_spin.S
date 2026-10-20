#include <rsp.inc>

# Hang probe ucode: loops forever, no DMA, no break. Only a halt from the CPU
# side stops it.
    .set noreorder
    .set at
    .text
    .globl _start
_start:
1:  j       1b
    nop

    .data
    .align 3
    .word 0x48414E47, 0
