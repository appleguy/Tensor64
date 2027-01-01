.set noreorder
.set noat
.set mips3

# Two halfwords in the unused word between vq_vector and vq_extra.
.equ row_limit, -31660
.equ back, -31658
.equ front, -31676
.equ extra_open, -31652
.equ rom_there, -31528
.equ idle_reads, -31666

.section .text
.globl head_init
head_init:
    ori   $t0, $zero, head_split
    ori   $t1, $zero, head_end
    sh    $t0, row_limit($gp)
    sh    $zero, idle_reads($gp)
    j     claim_init
     sh   $t1, back($gp)

.globl head_launch
head_launch:
    # This call site is specific to flow's O projection. s0 is band,
    # s3 holds position << 16, and s7 is the number of bands.
    lbu   $t0, rom_there($gp)
    bnez  $t0, project
     lui  $t0, 0x802c
    lw    $t0, 0x52a0($t0)
    addiu $t1, $zero, 1
    bne   $t0, $t1, project
     sra  $t2, $s3, 16
    bnez  $t2, bands_ready
     addiu $t1, $s0, 1
    bne   $t1, $s7, project
     nop
bands_ready:
    lhu   $t3, back($gp)
    lw    $t4, front($gp)
    subu  $t3, $t3, $t4
    blez  $t3, project
     lui  $t0, 0x803b
    lw    $t0, 0x551c($t0)          # flow.count
    subu  $t0, $t0, $t2
    multu $t0, $s7
    mflo  $t0
    subu  $t0, $t0, $t1
    multu $t0, $a3                 # Exclude the current launch.
    mflo  $t0
    lui   $t2, %hi(reserve_bytes)
    addiu $t2, $t2, %lo(reserve_bytes)
    subu  $t1, $t0, $t2
    blez  $t1, project
     lui  $t0, 0x802a
    addiu $t0, $t0, -26448         # vq
    lbu   $t2, 0x920($t0)
    bnez  $t2, project
     lw   $t2, 0x90c($t0)          # pi_put
    lw    $t5, 0x91c($t0)          # pi_done
    bne   $t2, $t5, project
     lw   $t5, 0x908($t0)          # sd_put
    lw    $t2, 0x914($t0)          # sd_posted
    bne   $t2, $t5, project        # Known work gets first access.
     lbu  $t6, extra_open($gp)
    lw    $t2, 0x918($t0)          # sd_done
    xor   $t2, $t2, $t5
    or    $t2, $t2, $t6
    addiu $sp, $sp, -80
    sd    $ra, 72($sp)
    sd    $a0, 32($sp)
    sd    $a1, 40($sp)
    sd    $a2, 48($sp)
    sd    $a3, 56($sp)
    bnez  $t2, kick                # Observe HEAD before trying another.
     addiu $t2, $zero, sector_bound_bytes
    divu  $zero, $t1, $t2
    mflo  $t1
    beqz  $t1, restore
     lhu  $t0, back($gp)
.if demand_check
    sh    $t0, 68($sp)
.endif
    addiu $t2, $zero, head_width
    sltu  $t5, $t2, $t1
    bnezl $t5, 1f
     move $t1, $t2
1:
    sltu  $t5, $t3, $t1
    bnezl $t5, 1f
     move $t1, $t3
1:
    ori   $t2, $zero, head_split
    sltu  $t5, $t2, $t0
    beqz  $t5, from_rows
     subu $t3, $t0, $t2
    sltu  $t5, $t3, $t1
    bnezl $t5, 1f
     move $t1, $t3
1:
    lui   $a2, %hi(preview_adjust)
    b     post
     addiu $a2, $a2, %lo(preview_adjust)
from_rows:
    lui   $a2, %hi(rows_base)
    addiu $a2, $a2, %lo(rows_base)
post:
    subu  $t0, $t0, $t1
    lui   $a0, %hi(head_lba)
    addiu $a0, $a0, %lo(head_lba)
    addu  $a0, $a0, $t0
    sll   $t2, $t0, 9
    addu  $a2, $a2, $t2
    move  $a1, $t1
    move  $a3, $zero
    jal   queue_sd
     sw   $t0, 64($sp)
    beqz  $v0, restore
     lw   $t0, 64($sp)
    sh    $t0, back($gp)
    lhu   $t3, idle_reads($gp)
    ori   $t2, $zero, head_split
    addiu $t3, $t3, 1
    sh    $t3, idle_reads($gp)
    sltu  $t1, $t0, $t2
    bnezl $t1, 1f
     move $t2, $t0
1:
    sh    $t2, row_limit($gp)
.if demand_check
    jal   queue_kick
     nop
    lhu   $t0, 68($sp)
    ori   $t1, $zero, head_end
    bne   $t0, $t1, restore
     lw   $t0, front($gp)
    ori   $t1, $zero, head_split
    sltu  $t1, $t0, $t1
    beqz  $t1, restore
     lui  $a0, %hi(head_lba)
    # The next real prefix sector is now demanded while the suffix is in flight.
    addiu $a0, $a0, %lo(head_lba)
    addu  $a0, $a0, $t0
    lui   $a2, %hi(rows_base)
    addiu $a2, $a2, %lo(rows_base)
    sll   $t1, $t0, 9
    addu  $a2, $a2, $t1
    addiu $a1, $zero, 1
    move  $a3, $zero
    jal   queue_sd
     sw   $t0, 64($sp)
    beqz  $v0, restore
     lw   $t0, 64($sp)
    addiu $t0, $t0, 1
    sw    $t0, front($gp)
.endif
kick:
    jal   queue_kick
     nop
restore:
    ld    $a0, 32($sp)
    ld    $a1, 40($sp)
    ld    $a2, 48($sp)
    ld    $a3, 56($sp)
    ld    $ra, 72($sp)
    addiu $sp, $sp, 80
project:
    j     launch_project
     nop

.globl head_early
head_early:
    # Record both resident ends before pv_fetch loads the missing middle.
    ori   $t0, $zero, head_end
    lhu   $t1, back($gp)
    subu  $t0, $t0, $t1
    addu  $t0, $t0, $s6
    j     fetch_continue
     sw   $t0, -31680($gp)

.globl burst_shape
burst_shape:
    # This branch only handles the second extent in the original burst.
    lhu   $t0, back($gp)
    lw    $s7, front($gp)
    subu  $s7, $t0, $s7
    addiu $t0, $zero, head_width
    sltu  $t1, $t0, $s7
    bnezl $t1, 1f
     move $s7, $t0
1:
    addiu $a2, $s7, -1
    sll   $a2, $a2, 4
    ori   $a2, $a2, 0x1005
    j     burst_post
     sll  $t0, $s7, 9

# — t64-build (gpt-6.2-sol, medium)
