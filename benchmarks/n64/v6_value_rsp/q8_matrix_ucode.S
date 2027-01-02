.section .rodata
.balign 16
.globl rsp_q8_matrix_text_start
.globl rsp_q8_matrix_text_end
rsp_q8_matrix_text_start:
#ifndef TB_Q8_MATRIX_IMAGE
#define TB_Q8_MATRIX_IMAGE "rsp_q8_matrix.bin"
#endif
.incbin TB_Q8_MATRIX_IMAGE
rsp_q8_matrix_text_end:
