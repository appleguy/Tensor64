.set noreorder
.set noat
.set mips3

.text
.globl head6_init_hook
head6_init_hook:
    addiu $sp, $sp, -48
    sd    $ra, 40($sp)
    jal   head6_init_state
     nop
    ld    $ra, 40($sp)
    j     h6_peak_init
     addiu $sp, $sp, 48

.globl head6_launch_hook
head6_launch_hook:
    lbu   $t0, -31528($gp)       # rom.there
    bnez  $t0, .Llate
     lui  $t0, %hi(h6_phase)
    lw    $t0, %lo(h6_phase)($t0)
    addiu $t1, $zero, 1
    bne   $t0, $t1, .Llate
     nop
    addiu $sp, $sp, -48
    sd    $ra, 40($sp)
    jal   h6_late_run
     nop
    sd    $v0, 32($sp)
    lw    $a0, 672($sp)          # layer at 624 in attention_rows' frame
    lui   $a2, %hi(h6_positions)
    lw    $a2, %lo(h6_positions)($a2)
    or    $a1, $s3, $s0          # position << 16 | band
    sll   $a2, $a2, 16
    or    $a2, $a2, $s7
    jal   head6_after_launch
     lw   $a3, 544($sp)          # O band bytes at 496 in original frame
    ld    $ra, 40($sp)
    ld    $v0, 32($sp)
    jr    $ra
     addiu $sp, $sp, 48
.Llate:
    j     h6_late_run
     nop

.globl head6_step_hook
head6_step_hook:
    lui   $t0, %hi(head6_pending)
    lw    $t0, %lo(head6_pending)($t0)
    beqz  $t0, .Lstep
     nop
    addiu $sp, $sp, -64
    sd    $ra, 56($sp)
    sd    $a0, 48($sp)
    jal   head6_before_step
     sd   $a1, 40($sp)
    ld    $ra, 56($sp)
    ld    $a0, 48($sp)
    ld    $a1, 40($sp)
    addiu $sp, $sp, 64
.Lstep:
    addiu $sp, $sp, -72          # replay vq_step prologue
    j     h6_step_continue
     sd   $s0, 40($sp)

.globl head6_drain_hook
head6_drain_hook:
    lui   $t0, %hi(head6_pending)
    lw    $t0, %lo(head6_pending)($t0)
    beqz  $t0, .Ldrain
     nop
    addiu $sp, $sp, -48
    sd    $ra, 40($sp)
    jal   head6_before_boundary
     nop
    ld    $ra, 40($sp)
    addiu $sp, $sp, 48
.Ldrain:
    addiu $sp, $sp, -128         # replay vq_drain prologue
    j     h6_drain_continue
     sd   $s3, 72($sp)

.globl head6_gap_return
head6_gap_return:
    lui   $t0, %hi(head6_pending)
    lw    $t0, %lo(head6_pending)($t0)
    beqz  $t0, .Lgap_return
     nop
    jal   head6_before_boundary
     nop
.Lgap_return:
    ld    $ra, 48($sp)
    jr    $ra
     addiu $sp, $sp, 56

.globl head6_output_hook
head6_output_hook:
    addiu $sp, $sp, -48
    sd    $ra, 40($sp)
    sd    $v0, 32($sp)
    jal   head6_output
     move $a0, $s6
    ld    $ra, 40($sp)
    ld    $v0, 32($sp)
    j     h6_fetch_continue
     addiu $sp, $sp, 48

#ifdef HEAD6_LIFECYCLE
.globl head6_retire_hook
head6_retire_hook:
    addiu $sp, $sp, -64
    sd    $ra, 56($sp)
    sd    $v0, 48($sp)
    jal   head6_retire
     sd   $v1, 40($sp)
    ld    $ra, 56($sp)
    ld    $v0, 48($sp)
    ld    $v1, 40($sp)
    jr    $ra
     addiu $sp, $sp, 64
#endif

.globl head6_report_hook
head6_report_hook:
    addiu $sp, $sp, -80
    sd    $ra, 72($sp)
    sd    $a0, 64($sp)
    sd    $a1, 56($sp)
    sd    $a2, 48($sp)
    jal   head6_report
     sd   $a3, 40($sp)
    ld    $ra, 72($sp)
    ld    $a0, 64($sp)
    ld    $a1, 56($sp)
    ld    $a2, 48($sp)
    ld    $a3, 40($sp)
    j     fprintf
     addiu $sp, $sp, 80

.globl head6_burst_shape
head6_burst_shape:
    lhu   $t0, -31658($gp)       # queued suffix frontier
    lw    $s7, -31676($gp)       # queued ordinary prefix
    subu  $s7, $t0, $s7
    addiu $t0, $zero, 128
    sltu  $t1, $t0, $s7
    bnezl $t1, 1f
     move $s7, $t0
1:
    addiu $a2, $s7, -1
    sll   $a2, $a2, 4
    ori   $a2, $a2, 0x1005
    j     h6_burst_post
     sll  $t0, $s7, 9

# — t64-build (gpt-6.2-sol, medium)
