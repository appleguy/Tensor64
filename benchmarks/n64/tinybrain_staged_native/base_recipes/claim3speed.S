
.set noreorder
.set noat
.set mips3
.section .text
.globl a_init_strip
a_init_strip:
    lui   $t0, 0x807f
    lui   $t1, 0x8056
    addiu $t2, $t1, 0x38a0
    addiu $t1, $t1, 0x3240
    sw    $t1, 0x7000($t0)
    sw    $t2, 0x7004($t0)
    sw    $zero, 0x7008($t0)
    sw    $zero, 0x700c($t0)
    sd    $zero, 0x7010($t0)
    sd    $zero, 0x7018($t0)
    sd    $zero, 0x7020($t0)
    sd    $zero, 0x7028($t0)
    sd    $zero, 0x7030($t0)
    sw    $zero, 0x7038($t0)
    j     a_opening_load
     nop

.globl a_save_strip
a_save_strip:
    # s1 is the current raw base. The pending tuple is replaced only after
    # the preceding tuple was folded by the first launch or explicit drain.
    lui   $v1, 0x807f
    addiu $t0, $s1, 0x660
    sw    $t0, 0x7004($v1)
    lui   $v1, 0x8056
    j     a_save_tuple
     or   $v0, $v0, $a2
.set noreorder
.set noat
.set mips3

.equ state_hi,      0x807f
.equ raw,           0x7000
.equ stage,         0x7008
.equ claims,        0x700c
.equ old_index,     0x7010
.equ old_bits,      0x7014
.equ old_mask,      0x7018
.equ old_bytes,     0x701c
.equ late_count,    0x7020
.equ gives,         0x7024
.equ full_since,    0x7028
.equ full_ticks,    0x702c
.equ dead_count,    0x7030
.equ fault_count,   0x7034
.equ old_completed, 0x7038

.section .text
.globl q6_read_index
q6_read_index:
    # Enter only when the ordinary vs_read index check fails. a3 is the
    # requested index, v1 the ordinary release index including Q4 debt.
    lui   $t0, state_hi
    lw    $t1, stage($t0)
    addiu $t2, $zero, 1
    bne   $t1, $t2, read_bad
     lw   $t1, old_index($t0)
    bne   $v1, $t1, read_bad
     addiu $t1, $t1, 1
    bne   $a3, $t1, read_bad
     nop
    j     a_read_checked
     nop
read_bad:
    j     a_read_failed
     nop

.globl q6_take_ready
q6_take_ready:
    # Enter with the original vs_take spill frame and an existing holding.
    lui   $t0, state_hi
    lw    $v0, stage($t0)
    addiu $v1, $zero, 1
    bne   $v0, $v1, take_bad
     lui  $s8, 0x802a
    addiu $s8, $s8, -26448
    lw    $s5, old_index($t0)
    lw    $v0, 0x91c($s8)
    addiu $s5, $s5, 1
    sltu  $v0, $s5, $v0
    beqz  $v0, take_bad
     andi $s5, $s5, 63
    # 0x80563240 XOR 0x807f7640
    lw    $v0, raw($t0)
    lui   $v1, 0x29
    ori   $v1, $v1, 0x4400
    xor   $v0, $v0, $v1
    sw    $v0, raw($t0)
    sb    $zero, -31224($gp)
    addiu $v1, $zero, 2
    j     a_take_landing
     sw   $v1, stage($t0)
    .space 20
take_bad:
    j     a_take_failed
     nop

.globl q6_packet_end
q6_packet_end:
    # Called at the Q6 row-band boundary in project_matrix. s1 is row.
    addiu $sp, $sp, -40
    sd    $ra, 32($sp)
    lui   $t0, state_hi
    lw    $v0, stage($t0)
    beqz  $v0, consider
     nop
    jal   q6_give_old
     nop
consider:
    lui   $t0, 0x802c
    lw    $v0, 0x52a0($t0)          # rh.phase
    addiu $v1, $zero, 1
    bne   $v0, $v1, fold_now
     sltiu $v0, $s1, 704            # The next row stays in this expert.
q6_before_error:
    beqz  $v0, fold_now
     lui  $t0, 0x8008
q6_read_error:
    lw    $v0, 0x3b24($t0)          # v8r.errors
    bnez  $v0, card_fault
     lui  $t1, 0x802a
    addiu $t1, $t1, -26448          # vq
    lw    $v0, 0x910($t1)
    lw    $v1, 0x91c($t1)
    addiu $a0, $v0, 1
    sltu  $v1, $a0, $v1
q6_if_late:
    beqz  $v1, refuse_late
     andi $a1, $a0, 63
    addiu $t2, $t1, -3200           # ve
    addu  $t2, $t2, $a1
    lbu   $t2, 0x50($t2)
    bnez  $t2, refuse_dead
     lui  $t0, state_hi
    # Store the exact released FIFO index and the matching wave release bit.
    lui   $t2, 0x802c
    addiu $t2, $t2, 0x1d68
    lw    $a0, 280($sp)             # project_matrix expert argument
    addu  $a0, $t2, $a0
    lbu   $a0, 44($a0)              # slot_by_expert[expert]
    sll   $a0, $a0, 2
    addu  $a0, $a0, $t2
    addiu $a0, $a0, 212             # &mr_wave.released[slot]
    srl   $a1, $s1, 6
    addiu $a1, $a1, 16
    addiu $a2, $zero, 1
    sllv  $a1, $a2, $a1
    lhu   $v1, -30($t1)             # vs.packet.padded
    sw    $v0, old_index($t0)
    sw    $a0, old_bits($t0)
    sw    $a1, old_mask($t0)
    sw    $v1, old_bytes($t0)
    sw    $a2, stage($t0)
    ld    $ra, 32($sp)
    jr    $ra
     addiu $sp, $sp, 40
.equ refuse_late, fold_now
.equ refuse_dead, fold_now
.space 36
fold_now:
    jal   a_fold_tail
     nop
    lui   $t0, state_hi
    lw    $v0, raw($t0)
    lui   $v1, 0x8056
    addiu $v1, $v1, 0x3240
    beq   $v0, $v1, fold_done
     sw   $v1, raw($t0)
    sb    $zero, -31224($gp)
fold_done:
    ld    $ra, 32($sp)
    jr    $ra
     addiu $sp, $sp, 40

card_fault:
    .space 16
card_fold:
    jal   a_fold_tail
     nop
    jal   a_release
     nop
    ld    $ra, 32($sp)
    addiu $sp, $sp, 40
q6_fault_exit:
    j     a_projection_abort
     lui  $s4, 0x803b

q6_give_old:
    lui   $t0, state_hi
    lw    $v0, old_bits($t0)
    lw    $v1, old_mask($t0)
    lw    $a0, 0($v0)
    and   $a1, $a0, $v1
    bnez  $a1, give_failed
     or   $a0, $a0, $v1
    lui   $a1, 0x802a
    lw    $a1, -24128($a1)          # vq.released
    lw    $v1, old_index($t0)
    bne   $a1, $v1, give_failed
     nop
    sw    $a0, 0($v0)
    lw    $a0, old_bytes($t0)
    j     a_give_landing
     sw   $zero, stage($t0)
    .space 40
give_failed:
    j     a_retain
     addiu $a0, $zero, 244


q6_after_fold_release:
    addiu $sp, $sp, -40
    sd    $ra, 32($sp)
    jal   q6_give_old
     nop
    ld    $ra, 32($sp)
    j     a_beside
     addiu $sp, $sp, 40

.section .q6release,"ax",@progbits
.globl q6_release
q6_release:
    lui   $t0, state_hi
    lw    $v0, stage($t0)
    beqz  $v0, release_now
     nop
    jr    $ra
     nop
release_now:
    j     a_release
     nop

.globl q6_abort_drain
q6_abort_drain:
    lui   $t0, state_hi
    lw    $v0, stage($t0)
    beqz  $v0, abort_no_debt
     nop
    addiu $sp, $sp, -40
    sd    $ra, 32($sp)
    jal   a_drain
     nop
    # The old slab and landing were complete before the second claim.
    jal   a_fold_tail
     nop
    ld    $ra, 32($sp)
    j     q6_give_old
     addiu $sp, $sp, 40
abort_no_debt:
    j     a_drain
     nop

.globl q6_post_fold
q6_post_fold:
    lui   $t0, state_hi
    lw    $v0, stage($t0)
    bnez  $v0, q6_after_fold_release
     nop
    j     a_beside
     nop

# — t64-build (gpt-6.2-sol, medium)
