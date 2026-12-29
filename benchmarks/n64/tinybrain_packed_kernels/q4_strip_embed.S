/* Assemble with TB_PK_Q4S_BIN naming the linked strip text. */
.section .rodata
.balign 16
.globl tb_pk_q4s_start, tb_pk_q4s_end
tb_pk_q4s_start:
.incbin TB_PK_Q4S_BIN
tb_pk_q4s_end:
