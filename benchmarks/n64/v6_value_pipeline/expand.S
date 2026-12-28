/* DMEM holds the exact FP32 code table, two native stripes, expanded words,
 * and physical source/destination addresses supplied by the CPU. */
.set noreorder
.text
.balign 8
.global _start
_start:
    lw      $t0, 0xe20($zero)
    ori     $t1, $zero, 0x400
    lui     $t2, 0x2200              /* 544-byte skip, 2 lines of 272 */
    ori     $t2, $t2, 0x110f
    mtc0    $t1, $0
    mtc0    $t0, $1
    mtc0    $t2, $2
1:
    mfc0    $t0, $6
    nop
    bnez    $t0, 1b
    nop

    ori     $a0, $zero, 0x402       /* first code byte after FP16 scale */
    ori     $a1, $zero, 0x620
    ori     $a2, $zero, 0x622       /* end of 16 blocks, measured from codes */
2:
    .set offset, 0
    .rept 8
        lbu     $t0, offset($a0)
        lbu     $t1, offset+1($a0)
        lbu     $t2, offset+2($a0)
        lbu     $t3, offset+3($a0)
        sll     $t0, $t0, 2
        sll     $t1, $t1, 2
        sll     $t2, $t2, 2
        sll     $t3, $t3, 2
        lw      $t0, 0($t0)
        lw      $t1, 0($t1)
        lw      $t2, 0($t2)
        lw      $t3, 0($t3)
        sw      $t0, offset*4($a1)
        sw      $t1, (offset+1)*4($a1)
        sw      $t2, (offset+2)*4($a1)
        sw      $t3, (offset+3)*4($a1)
        .set offset, offset+4
    .endr
    addiu   $a0, $a0, 34
    bne     $a0, $a2, 2b
    addiu   $a1, $a1, 128

    lw      $t0, 0xe24($zero)
    ori     $t1, $zero, 0x620
    ori     $t2, $zero, 2047
    mtc0    $t1, $0
    mtc0    $t0, $1
    mtc0    $t2, $3
3:
    mfc0    $t0, $6
    nop
    bnez    $t0, 3b
    nop
    break   0
    nop
