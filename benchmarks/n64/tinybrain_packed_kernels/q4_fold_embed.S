/* Assemble with TB_PK_Q4F_BIN naming the linked fold text. */
.section .rodata
.balign 16
.globl tb_pk_q4f_start_code, tb_pk_q4f_end_code
tb_pk_q4f_start_code:
.incbin TB_PK_Q4F_BIN
tb_pk_q4f_end_code:
