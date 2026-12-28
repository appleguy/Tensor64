.section .data
.balign 16
.globl rsp_gemv_w8_text_start, rsp_gemv_w8_text_end
rsp_gemv_w8_text_start:
.incbin "obj/w8.text"
rsp_gemv_w8_text_end:
.balign 16
.globl rsp_gemv_w8_data_start, rsp_gemv_w8_data_end
rsp_gemv_w8_data_start:
.incbin "obj/w8.data"
rsp_gemv_w8_data_end:
