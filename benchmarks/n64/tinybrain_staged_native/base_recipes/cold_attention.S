/* Only the two pa_open call sites go through this entry. Their 56-sector Q4
 * items occupy 54 sectors in the tight card view. Preserve the other types. */
.set noreorder
.set noat
.text
.globl tight_attention_sd
tight_attention_sd:
    addiu   $at, $zero, 56
    bne     $a1, $at, 1f
     nop
    addiu   $a1, $zero, 54
1:  j       original_sd
     nop

/* — t64-build (gpt-6.2-sol, medium) */
