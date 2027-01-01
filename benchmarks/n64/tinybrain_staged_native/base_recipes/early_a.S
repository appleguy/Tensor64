.set noreorder
.set noat
.set mips3
.section .text
.globl open_mode
open_mode:
    addiu $sp, $sp, -48
    sd $ra, 40($sp)
    sd $s0, 32($sp)
    mfc0 $s0, $9
wait_settled:
    lui $a0, 0x1fff
    jal a_peek
     ori $a0, $a0, 0x50
    lui $v1, 0xffc0
    ori $v1, $v1, 0xc000
    and $v0, $v0, $v1
    addiu $v1, $zero, 0x4000
    beq $v0, $v1, settled
     mfc0 $v0, $9
    subu $v0, $v0, $s0
    li $v1, 70312500
    sltu $v0, $v0, $v1
    bnez $v0, wait_settled
     nop
    jal a_fail
     addiu $a0, $zero, 251
settled:
    lui $a0, 0x1fff
    ori $a0, $a0, 0x5c
    jal a_poke
     addiu $a1, $zero, 0x5d07
    lui $a0, 0x1fff
    ori $a0, $a0, 0x40
    lui $a1, 0x5343
    ori $a1, $a1, 0x000e
    ld $ra, 40($sp)
    ld $s0, 32($sp)
    j a_poke
     addiu $sp, $sp, 48

.globl open_status
open_status:
    addiu $sp, $sp, -32
    sd $ra, 24($sp)
    jal a_peek
     nop
    lui $v1, 0xff3f
    ori $v1, $v1, 0xffff
    and $v0, $v0, $v1
    ld $ra, 24($sp)
    jr $ra
     addiu $sp, $sp, 32

.globl begin_before_image
begin_before_image:
    addiu $sp, $sp, -56
    sd $ra, 48($sp)
    sd $s1, 40($sp)
    jal a_peek
     nop
    sw $v0, 32($sp)
    addiu $v0, $zero, 1
    sb $v0, 1($s0)
    addiu $a0, $zero, 105
    move $a1, $zero
    jal a_command
     addiu $a2, $zero, 1
    beqz $v0, early_fail
     addiu $a0, $zero, 105
    move $a1, $zero
    jal a_command
     addiu $a2, $zero, 2
    beqz $v0, early_fail
     lui $a0, 0x1fff
    jal a_peek
     ori $a0, $a0, 8
    sw $v0, 36($s0)
    andi $v0, $v0, 7
    addiu $v1, $zero, 7
    bne $v0, $v1, early_fail
     addiu $a0, $s0, 28
    jal a_mapping
     nop
    beqz $v0, early_fail
     nop
    jal a_epoch
     lw $s1, 12($s0)
    bne $v0, $s1, early_fail
     nop
    jal open_mode
     nop
    lui $a0, 0x1fff
    jal a_peek
     ori $a0, $a0, 0x40
    srl $v0, $v0, 16
    addiu $v1, $zero, 0x5b06
    bne $v0, $v1, early_fail
     lui $a0, 0x1fff
    ori $a0, $a0, 0x50
    lui $a1, 0x5dd4
    jal a_poke
     ori $a1, $a1, 0x5353
    jal check_empty
     nop
    lw $v0, 32($sp)
    ld $ra, 48($sp)
    ld $s1, 40($sp)
    jr $ra
     addiu $sp, $sp, 56

.globl check_empty
check_empty:
    addiu $sp, $sp, -32
    sd $ra, 24($sp)
    lui $a0, 0x1fff
    jal open_status
     ori $a0, $a0, 0x50
    addiu $v1, $zero, -8129
    and $v0, $v0, $v1
    lui $v1, 0x8000
    bne $v0, $v1, early_fail
     move $v0, $zero
    ld $ra, 24($sp)
    jr $ra
     addiu $sp, $sp, 32
early_fail:
    jal a_fail
     addiu $a0, $zero, 251

# — t64-build (gpt-6.2-sol, medium)
