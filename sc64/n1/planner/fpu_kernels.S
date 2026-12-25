/* Warm timed VR4300 paths. See cpu_fpu.c for arguments and sample fields. */
    .text
    .set noreorder
    .set noat
    .set mips3

    .macro sample name, width, op, fmt, path, mixed
    .balign 32
    .globl \name
    .ent \name
\name:
    or $t3, $zero, $zero
    .ifnc \op,integer
        .ifc \fmt,s
            lwc1 $f8, 4($a2)
            lwc1 $f4, 12($a2)
            lwc1 $f6, 20($a2)
        .else
            ldc1 $f8, 0($a2)
            ldc1 $f4, 8($a2)
            ldc1 $f6, 16($a2)
        .endif
        mov.\fmt $f0, $f8
    .endif
    mfc0 $t0, $9
1:
    .rept \width / 2
        .ifc \op,integer
            addiu $t3, $t3, 1
            addiu $t3, $t3, 1
        .else
            .if \path == 1
                \op\().\fmt $f2, $f0, $f4
            .elseif \path == 2
                \op\().\fmt $f0, $f8, $f4
            .else
                \op\().\fmt $f2, $f8, $f4
            .endif
            .if \mixed
                addiu $t3, $t3, 1
            .endif
            .if \path == 1
                \op\().\fmt $f0, $f2, $f6
            .else
                \op\().\fmt $f0, $f8, $f6
            .endif
            .if \mixed
                addiu $t3, $t3, 1
            .endif
        .endif
    .endr
    addiu $a1, $a1, -1
    bnez $a1, 1b
    nop
    mfc0 $t1, $9
    sw $t0, 0($a0)
    sw $t1, 4($a0)
    .ifc \op,integer
        sd $zero, 8($a0)
    .else
        .ifc \fmt,s
            sw $zero, 8($a0)
            swc1 $f0, 12($a0)
        .else
            sdc1 $f0, 8($a0)
        .endif
    .endif
    jr $ra
    sw $t3, 16($a0)
    .end \name
    .endm

    .macro widths name, op, fmt, path, mixed
    sample \name\()_32, 32, \op, \fmt, \path, \mixed
    sample \name\()_64, 64, \op, \fmt, \path, \mixed
    .endm

    .macro variants op, fmt
    widths fpu_\op\()_\fmt\()_ind, \op, \fmt, 0, 0
    widths fpu_\op\()_\fmt\()_dep, \op, \fmt, 1, 0
    widths fpu_\op\()_\fmt\()_ind_int, \op, \fmt, 0, 1
    widths fpu_\op\()_\fmt\()_dep_int, \op, \fmt, 1, 1
    widths fpu_\op\()_\fmt\()_waw, \op, \fmt, 2, 0
    .endm

    widths fpu_integer, integer, s, 0, 0
    variants add, s
    variants mul, s
    variants div, s
    variants add, d
    variants mul, d
    variants div, d
    widths fpu_mul_s_pow2, mul, s, 0, 0
    widths fpu_mul_d_pow2, mul, d, 0, 0
