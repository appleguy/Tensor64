/* TB_PK_SW_BIN is the linked RSP .text binary. */
.section .rodata
.balign 16
.globl tb_pk_sw_start, tb_pk_sw_end
tb_pk_sw_start:
.incbin TB_PK_SW_BIN
tb_pk_sw_end:
