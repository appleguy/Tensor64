/* HOST source: fixed hot Count bracket. All setup/cache work precedes Count.
 * o64 ABI: a0=kernel, a1=data, a2=(flags<<16)|7, a3=result.
 * a2 bits0..15=seed7, 16..19=flags, 20..31=payload word length.
 * flags: bit0=clean/invalidate D, bit1=uncached data, bit2=invalidate I.
 * Generated kernels use t0..t4/v0/ra; preserve t5..t9/a0/a1/a2/a3. */
.set noreorder
.set noat
.set nomacro
.text
.balign 16384
.globl cpu_measure
.type cpu_measure,@function
cpu_measure:
    daddiu $sp,$sp,-16
    sd $ra,0($sp)
    srl $t7,$a2,20
    srl $t5,$a2,16
    andi $t5,$t5,15
    andi $a2,$a2,0xffff
    /* Warm payload and this wrapper without returning through C. */
    lui $t6,0xdfff
    ori $t6,$t6,0xffff
    and $t9,$a0,$t6
    jalr $t9
    nop
    /* Reset all data/guards after the warm payload (which may store). */
    addiu $t6,$zero,0x1234
    .irp offset,0,4,8,12,16,20,24,28,32,36,40,44,48,52,56,60
    sw $t6,\offset($a1)
    .endr
    andi $t6,$t5,4
    beq $t6,$zero,1f
    nop
    sll $t7,$t7,2
    addu $t7,$t7,$t9
    addu $t6,$t9,$zero
4:
    cache 0x10,0($t6)
    addiu $t6,$t6,32
    sltu $t4,$t6,$t7
    bne $t4,$zero,4b
    nop
1:
    addu $t9,$a0,$zero
    andi $t7,$t5,3
    addiu $t6,$zero,2
    beq $t7,$t6,3f
    nop
    bne $t7,$zero,2f
    nop
    lw $t6,0($a1)
    lw $t6,16($a1)
    b 3f
    nop
2:
    cache 0x15,0($a1)
    cache 0x15,16($a1)
3:
    sync
    .balign 32
.globl cpu_count_start
cpu_count_start:
    mfc0 $t8,$9
    jalr $t9
    nop
.globl cpu_count_end
cpu_count_end:
    mfc0 $t9,$9
    nop
    nop
    sw $t8,0($a3)
    sw $t9,4($a3)
    sw $v0,8($a3)
    ld $ra,0($sp)
    daddiu $sp,$sp,16
    jr $ra
    nop
.size cpu_measure,.-cpu_measure
