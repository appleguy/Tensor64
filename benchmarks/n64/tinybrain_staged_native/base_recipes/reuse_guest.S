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
