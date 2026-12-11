/* Set the live stack before libdragon constructors and C code. The linker script's ENTRY(_start)
 * selects the upstream entrypoint by default; this target overrides it and tail-jumps to _start. */

.set noreorder
.set noat

.globl __stack
.equ __stack, 0x801F0000

.section .boot,"ax",@progbits
.globl t64_stack_entry
.ent t64_stack_entry
t64_stack_entry:
    lui     $sp, %hi(__stack)
    addiu   $sp, $sp, %lo(__stack)
    j       _start
    nop
.end t64_stack_entry
