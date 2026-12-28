.section .rodata
.balign 8
.global expand_start, expand_end
expand_start:
.incbin "obj/expand.bin"
expand_end:
