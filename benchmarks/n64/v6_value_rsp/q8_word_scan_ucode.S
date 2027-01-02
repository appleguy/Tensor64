.section .rodata
.macro scan format
.balign 16
.globl rsp_scan_\format\()_start
.globl rsp_scan_\format\()_end
rsp_scan_\format\()_start:
.incbin "rsp_scan_\format\().bin"
rsp_scan_\format\()_end:
.endm

scan q8n
scan q8
#ifdef TB_Q8_SCAN_COMPACT
scan compact
#ifdef TB_Q8_SCAN_RESCORE
scan rescore
#endif
#endif
