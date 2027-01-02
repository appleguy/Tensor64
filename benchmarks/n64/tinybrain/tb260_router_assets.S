.section .rodata
.balign 16
.globl tb260_router_code
tb260_router_code:
.incbin "rsp_tb260_router.bin"
.globl tb260_router_code_end
tb260_router_code_end:

.balign 16
.globl tb260_router_assets
tb260_router_assets:
.incbin "router-packets.bin"
.globl tb260_router_assets_end
tb260_router_assets_end:
