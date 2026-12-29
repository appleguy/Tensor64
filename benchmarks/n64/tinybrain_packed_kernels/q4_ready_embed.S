/* Both are separate PC=0 images. Use run_q4_ready.py to lower them. */
.section .rodata
.balign 16
.globl tb_pk_q4d_start,tb_pk_q4d_end
tb_pk_q4d_start:
.incbin TB_PK_Q4D_BIN
tb_pk_q4d_end:
.balign 16
.globl tb_pk_q4r_start,tb_pk_q4r_end
tb_pk_q4r_start:
.incbin TB_PK_Q4R_BIN
tb_pk_q4r_end:
