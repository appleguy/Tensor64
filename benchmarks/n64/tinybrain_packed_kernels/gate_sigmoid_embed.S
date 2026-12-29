/* Assemble with TB_PK_GS_BIN naming the gate_sigmoid.S text image. */
.section .rodata
.balign 16
.globl tb_pk_gs_start, tb_pk_gs_end
tb_pk_gs_start:
.incbin TB_PK_GS_BIN
tb_pk_gs_end:
