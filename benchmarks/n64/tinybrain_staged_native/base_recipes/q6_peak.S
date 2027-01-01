.set noreorder
.set noat
.set mips3

.text
.globl q6_peak_init
q6_peak_init:
    lui   $t0, %hi(q6_peak_ready)
    addiu $t0, $t0, %lo(q6_peak_ready)
    sd    $zero, 0($t0)
    sd    $zero, 8($t0)
    sd    $zero, 16($t0)
    j     q6_claim_init
     sd   $zero, 24($t0)

.globl q6_act_hook
q6_act_hook:
    # At the ACT jump table entry, s1 is the tile and s6 the band.
    lui   $t0, %hi(q6_phase)
    lw    $t0, %lo(q6_phase)($t0)
    addiu $t1, $zero, 1
    bne   $t0, $t1, original
     lui  $t0, %hi(q6_wave_layer)
    lw    $t0, %lo(q6_wave_layer)($t0)
    sltiu $t1, $t0, 12
    beqz  $t1, original
     ori  $t1, $zero, 0x0e49       # Q6-down layers 0, 3, 6, 9, 10 and 11.
    srlv  $t1, $t1, $t0
    andi  $t1, $t1, 1
    beqz  $t1, original
     ori  $t0, $zero, 0x5820
    multu $s1, $t0
    mflo  $t0
    sll   $t1, $s6, 8
    addu  $t0, $t0, $t1
    lui   $a0, %hi(q6_first_up - 0x800)
    addiu $a0, $a0, %lo(q6_first_up - 0x800)
    addu  $a0, $a0, $t0
    addiu $a1, $a0, 0x800
    lui   $a2, %hi(q6_chords)
    addiu $a2, $a2, %lo(q6_chords)
    sll   $a3, $s1, 8
    jal   q6_capture_band
     or   $a3, $a3, $s6
    j     q6_act_return
     nop
original:
    j     q6_original_act
     nop

# — t64-build (gpt-6.2-sol, medium)
