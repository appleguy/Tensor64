/* Keep libdragon's exact text and data symbols and alignment. */
.section .data
.balign 16
.globl rsp_scaled_i4_text_start, rsp_scaled_i4_text_end
rsp_scaled_i4_text_start:
.incbin "obj/batch.text"
rsp_scaled_i4_text_end:
.balign 16
.globl rsp_scaled_i4_data_start, rsp_scaled_i4_data_end
rsp_scaled_i4_data_start:
.incbin "obj/batch.data"
rsp_scaled_i4_data_end:
/* sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.203 */
