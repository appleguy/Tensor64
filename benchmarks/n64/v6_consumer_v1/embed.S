.section .rodata
.balign 16
.globl q4_start,q4_end,q6_start,q6_end
q4_start:
.incbin "obj/q4.bin"
q4_end:
.balign 16
q6_start:
.incbin "obj/q6.bin"
q6_end:
