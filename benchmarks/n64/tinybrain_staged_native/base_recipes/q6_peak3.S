.set noreorder
.set noat
.set mips3

.text
.globl q6_record_band
.ent q6_record_band
q6_record_band:
    lui   $t3, 0x00ff
    ori   $t3, $t3, 0xffff
    lui   $t4, 0x7fff
    ori   $t4, $t4, 0xffff
    addiu $t5, $a1, 256
    lui   $v1, 0x4180           # 16.0f
    mtc1  $v1, $f5
    lui   $v1, 0x4320           # 160.0f
    mtc1  $v1, $f4
    lui   $v1, 0x3f00           # 0.5f
    mtc1  $v1, $f2
    move  $t1, $zero            # Any subnormal output.
    move  $t2, $zero            # Largest unsigned magnitude.
    move  $t9, $zero            # Signed word for the first largest magnitude.
    move  $t6, $zero            # Previous rounded value and its magnitude.
    move  $t7, $zero
    lw    $v0, 0($a0)
.Lnext:
    lwc1  $f3, 0($a1)
    and   $t0, $v0, $t4
    mtc1  $t0, $f0
    mtc1  $v0, $f7
    mul.s $f0, $f0, $f5
    mtc1  $t0, $f6
    c.lt.s $f0, $f4
    addiu $a0, $a0, 4
    bc1f  .Lfar
     sltu $t8, $t2, $t7
    trunc.w.s $f1, $f0
    mul.s $f7, $f7, $f2
    mfc1  $v1, $f1
    addiu $a1, $a1, 4
    sll   $v1, $v1, 3
    addu  $v1, $a2, $v1
    lwc1  $f8, 4($v1)
    lwc1  $f1, 0($v1)
    mul.s $f0, $f0, $f8
    addiu $v1, $t7, -1          # Separate the multiply from the branch, too.
    bnez  $t8, .Lupdate
     sltu $v1, $v1, $t3
.Lhalf:
    add.s $f1, $f0, $f1
    or    $t1, $t1, $v1
.Ljoin:
    mul.s $f1, $f1, $f6
    nop
    add.s $f0, $f7, $f1
    nop
    mul.s $f0, $f0, $f3
    mfc1  $t6, $f0
    swc1  $f0, -4($a1)
    sll   $t7, $t6, 1
    bnel  $a1, $t5, .Lnext
     lw   $v0, 0($a0)           # Annulled at the end of the band.

    addiu $v1, $t7, -1
    sltu  $v1, $v1, $t3
    sltu  $t8, $t2, $t7
    beqz  $t8, .Ldone
     or   $t1, $t1, $v1
    move  $t9, $t6
.Ldone:
    sw    $t9, 0($a3)
    jr    $ra
     sw   $t1, 4($a3)

.Lupdate:
    move  $t2, $t7
    b     .Lhalf
     move $t9, $t6

.Lfar:
    mul.s $f7, $f7, $f2
    mov.s $f1, $f2
    addiu $v1, $t7, -1
    sltu  $v1, $v1, $t3
    addiu $a1, $a1, 4
    beqz  $t8, .Ljoin
     or   $t1, $t1, $v1
    move  $t2, $t7
    b     .Ljoin
     move $t9, $t6
.end q6_record_band

# — t64-build (gpt-6.2-sol, medium)
