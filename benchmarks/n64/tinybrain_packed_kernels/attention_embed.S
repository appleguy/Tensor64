/* Assemble alongside the unchanged packed projection embed.S. */
.section .rodata
.balign 16
.globl tb_pk_att_start, tb_pk_att_end
tb_pk_att_start:
.incbin TB_PK_ATT_BIN
tb_pk_att_end:
