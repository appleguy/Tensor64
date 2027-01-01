.set noreorder
.set noat
.set mips3

.text
.globl reuse_start_hook
reuse_start_hook:
    addiu $sp, $sp, -40
    sd    $ra, 32($sp)
    jal   reuse_start
     nop
    ld    $ra, 32($sp)
    j     reuse_open_mode
     addiu $sp, $sp, 40

.globl reuse_table_hook
reuse_table_hook:
    lui   $v1, %hi(reuse_kept)
    lw    $v1, %lo(reuse_kept)($v1)
    andi  $v1, $v1, 1
    or    $v0, $v0, $v1
    beqz  $v0, .Ltable_cold
     nop
    j     reuse_table_ready
     nop
.Ltable_cold:
#ifdef HEAD6_LIFECYCLE
    addiu $sp, $sp, -192
    sd    $ra, 184($sp)
    sd    $v0, 176($sp)
    sd    $v1, 168($sp)
    sd    $a0, 160($sp)
    sd    $a1, 152($sp)
    sd    $a2, 144($sp)
    sd    $a3, 136($sp)
    sd    $t0, 128($sp)
    sd    $t1, 120($sp)
    sd    $t2, 112($sp)
    sd    $t3, 104($sp)
    sd    $t4, 96($sp)
    sd    $t5, 88($sp)
    sd    $t6, 80($sp)
    sd    $t7, 72($sp)
    sd    $t8, 64($sp)
    sd    $t9, 56($sp)
    mfhi  $t0
    mflo  $t1
    sd    $t0, 48($sp)
    jal   head6_start_cold
     sd   $t1, 40($sp)
    ld    $t0, 48($sp)
    ld    $t1, 40($sp)
    mthi  $t0
    mtlo  $t1
    ld    $t9, 56($sp)
    ld    $t8, 64($sp)
    ld    $t7, 72($sp)
    ld    $t6, 80($sp)
    ld    $t5, 88($sp)
    ld    $t4, 96($sp)
    ld    $t3, 104($sp)
    ld    $t2, 112($sp)
    ld    $t1, 120($sp)
    ld    $t0, 128($sp)
    ld    $a3, 136($sp)
    ld    $a2, 144($sp)
    ld    $a1, 152($sp)
    ld    $a0, 160($sp)
    ld    $v1, 168($sp)
    ld    $v0, 176($sp)
    ld    $ra, 184($sp)
    addiu $sp, $sp, 192
#endif
    j     reuse_table_cold
     nop

.globl reuse_attention_hook
reuse_attention_hook:
    bnez  $a1, .Lattention_ready
     lui  $v1, %hi(reuse_kept)
    lw    $v1, %lo(reuse_kept)($v1)
    andi  $v1, $v1, 2
    bnez  $v1, .Lattention_ready
     lui  $v1, %hi(reuse_attention_reads)
    lw    $t2, %lo(reuse_attention_reads)($v1)
    addiu $t2, $t2, 1
    j     reuse_attention_cold
     sw   $t2, %lo(reuse_attention_reads)($v1)
.Lattention_ready:
    j     reuse_attention_ready
     nop

.globl reuse_finish_hook
reuse_finish_hook:
    addiu $sp, $sp, -64
    sd    $ra, 56($sp)
    sd    $s0, 48($sp)
    jal   reuse_close_reply
     move $s0, $a0
    lw    $t0, 4($s0)       # jl_session.bad after drain, release and guards
    bnez  $t0, .Lfinish
     nop
    jal   reuse_finish
     nop
    jal   reuse_report
     nop
.Lfinish:
    ld    $s0, 48($sp)
    ld    $ra, 56($sp)
    jr    $ra
     addiu $sp, $sp, 64

# — t64-build (gpt-6.2-sol, medium)
