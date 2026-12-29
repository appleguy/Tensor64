/* Link alongside attention_embed.S. */
.section .rodata
.balign 16
.globl tb_pk_sm_start, tb_pk_sm_end
tb_pk_sm_start:
.incbin TB_PK_SM_BIN
tb_pk_sm_end:
