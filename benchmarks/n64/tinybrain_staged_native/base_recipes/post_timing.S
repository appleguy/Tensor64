/* Peak3 queue timing hooks. t7–t9 are unused by the original vq_step. */
.set noreorder
.set noat
.text

/* A stuck or errored PI keeps its current timing, masks and ownership. */
.macro pi_idle
    lui     $t9, 0x000f
    ori     $t9, $t9, 0x4240
1:  lw      $t7, 0x10($t8)
    andi    $t7, $t7, 7
    beqz    $t7, 2f
     andi   $t7, $t7, 4
    bnez    $t7, pi_error
     addiu  $t9, $t9, -1
    bnez    $t9, 1b
     nop
    b       pi_stop
     addiu  $t7, $zero, 101
2:
.endm

.macro tune lat, pwd, rls
    addiu   $t7, $zero, \lat
    sw      $t7, 0x14($t8)
    addiu   $t7, $zero, \pwd
    sw      $t7, 0x18($t8)
    addiu   $t7, $zero, 7
    sw      $t7, 0x1c($t8)
    addiu   $t7, $zero, \rls
    sw      $t7, 0x20($t8)
.endm

.macro write_timing
    lui     $t8, 0xa460
    pi_idle
    tune    0, 3, 0
.endm

.macro restore_boot
    lui     $t8, 0xa460
    pi_idle
    tune    0x40, 0x12, 3
.endm

.globl relaxed_look
relaxed_look:
    lui     $t8, 0xa460
    pi_idle
    tune    8, 5, 0
    lw      $a2, 0x50($t5)
    pi_idle
    tune    0x40, 0x12, 3
    and     $t3, $a2, $t4
    j       look_checked
     move   $v0, $zero

.globl relaxed_normal
relaxed_normal:
    lui     $t8, 0xa460
    lw      $t7, 0x18($t8)
    addiu   $t9, $zero, 3
    beq     $t7, $t9, 1f
     nop
    pi_idle
    tune    0, 3, 0
1:  lw      $a2, 124($s0)
    j       normal_resume
     lhu    $v1, 16($t4)

.globl relaxed_normal_end
relaxed_normal_end:
    lui     $t8, 0xa460
    lw      $t7, 0x18($t8)
    addiu   $t9, $zero, 3
    bne     $t7, $t9, 1f
     nop
    pi_idle
    tune    0x40, 0x12, 3
1:  lw      $v1, 2324($a1)
    j       normal_end_resume
     lw     $v0, 2328($a1)

.globl relaxed_filler
relaxed_filler:
    write_timing
    sw      $t1, 0($t2)
    j       filler_resume
     lui    $t1, 0xa460

.globl relaxed_filler_end
relaxed_filler_end:
    restore_boot
    lw      $v0, 48($a0)
    j       filler_end_resume
     lw     $v1, 2324($a1)

.globl relaxed_retry
relaxed_retry:
    lui     $t8, %hi(retry_count)
    lw      $t7, %lo(retry_count)($t8)
    addiu   $t7, $t7, 1
    sw      $t7, %lo(retry_count)($t8)
    j       relaxed_look
     addiu  $t6, $zero, 1

pi_error:
    addiu   $t7, $zero, 100
pi_stop:
    sw      $t7, 8($a0)
    sb      $zero, 4($a0)
1:  b       1b
     nop

/* Called in main after SD release, just before the original END line. */
.globl relaxed_report
relaxed_report:
    /* Leave the o64 outgoing argument home area below the saved values. */
    addiu   $sp, $sp, -96
    sd      $ra, 88($sp)
    sd      $a0, 80($sp)
    sd      $v0, 72($sp)
    lui     $a1, %hi(retry_message)
    lui     $a2, %hi(retry_count)
    lw      $a2, %lo(retry_count)($a2)
    jal     report_printf
     addiu  $a1, $a1, %lo(retry_message)
    ld      $ra, 88($sp)
    ld      $a0, 80($sp)
    ld      $v0, 72($sp)
    addiu   $sp, $sp, 96
    lui     $a1, 0x8006
    j       report_resume
     move   $a3, $s1

.align 2
retry_count:
    .word   0
retry_message:
    .asciz  "TBDS,PITIMING,second_looks=%u\n"

/* — t64-build (gpt-6.2-sol, medium) */
