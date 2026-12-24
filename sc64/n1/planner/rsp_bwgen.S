/* RSP traffic generator for measure.c: DMAs `len` bytes between DMEM 0 and a RDRAM window, back to back, until the CPU sets SIG0.
 * Words at DMEM 0..16: base, window mask, len, delay loops between DMAs, direction (1: DMEM to RDRAM). Count of DMAs ends up at DMEM 0.
 * len is a power of two up to 4096 and the window a multiple of it. */
#include <rsp.inc>
.set noreorder
.set noat
.text
.globl _start
_start:
    lw    $16, 0($0)
    lw    $17, 4($0)
    lw    $18, 8($0)
    lw    $19, 12($0)
    lw    $20, 16($0)
    addiu $21, $18, -1
    move  $22, $0
    move  $23, $0
loop:
    mfc0  $8, $4
    andi  $9, $8, 0x80          /* SIG0: stop */
    bnez  $9, done
    addu  $10, $16, $22
1:  mfc0  $8, $4
    andi  $9, $8, 0x08          /* DMA queue full */
    bnez  $9, 1b
    nop
    mtc0  $0, $0
    mtc0  $10, $1
    bnez  $20, 2f
    nop
    mtc0  $21, $2
    b     3f
    nop
2:  mtc0  $21, $3
3:  mfc0  $8, $4
    andi  $9, $8, 0x0c          /* busy or full */
    bnez  $9, 3b
    nop
    addiu $23, $23, 1
    addu  $22, $22, $18
    and   $22, $22, $17
    move  $11, $19
4:  bgtz  $11, 4b
    addiu $11, $11, -1
    b     loop
    nop
done:
    sw    $23, 0($0)
    break
    nop
.data
    .word 0, 0, 0, 0
