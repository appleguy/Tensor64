/* Upper IMEM overlay, separate from the existing low Q6 strip image. */
.section .rodata
.balign 16
.globl tb_pk_head_start, tb_pk_head_end
tb_pk_head_start:
.incbin TB_PK_HEAD_BIN
tb_pk_head_end:
