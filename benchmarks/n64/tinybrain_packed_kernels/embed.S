.section .rodata
.balign 16
.globl tb_pk_q4_start, tb_pk_q4_end
tb_pk_q4_start:
.incbin TB_PK_Q4_BIN
.balign 8
tb_pk_q4_end:
.balign 16
.globl tb_pk_q6_start, tb_pk_q6_end
tb_pk_q6_start:
.incbin TB_PK_Q6_BIN
.balign 8
tb_pk_q6_end:
#ifdef TB_PK_ENABLE_STRIP
.balign 16
.globl tb_pk_strip_start, tb_pk_strip_end
tb_pk_strip_start:
.incbin TB_PK_STRIP_BIN
.balign 8
tb_pk_strip_end:
#endif
#ifdef TB_PK_ENABLE_Q8
.balign 16
.globl tb_pk_q8_start, tb_pk_q8_end
tb_pk_q8_start:
.incbin TB_PK_Q8_BIN
tb_pk_q8_end:
#endif
