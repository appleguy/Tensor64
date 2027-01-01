.section .rodata
.macro band width
.balign 16
.globl rsp_q8_band\width\()_text_start
.globl rsp_q8_band\width\()_text_end
rsp_q8_band\width\()_text_start:
.incbin "rsp_q8_band\width\().bin"
rsp_q8_band\width\()_text_end:
.endm

band 256
band 384
band 512
band 640
band 768
