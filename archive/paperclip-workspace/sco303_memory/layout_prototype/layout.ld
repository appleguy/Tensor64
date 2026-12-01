OUTPUT_ARCH(mips)
ENTRY(_start)
SECTIONS {
 . = 0x80000000;
 .boot : { *(.text) }
 .mem_code (NOLOAD) : ALIGN(16) { *(.mem_code) }
 .mem_data (NOLOAD) : ALIGN(16) { *(.mem_data) }
 .mem_bss (NOLOAD) : ALIGN(16) { *(.mem_bss) }
 .mem_stack (NOLOAD) : ALIGN(16) { *(.mem_stack) }
 .mem_heap (NOLOAD) : ALIGN(16) { *(.mem_heap) }
 .mem_framebuffer (NOLOAD) : ALIGN(16) { *(.mem_framebuffer) }
 .mem_tokenizer (NOLOAD) : ALIGN(16) { *(.mem_tokenizer) }
 .mem_activations (NOLOAD) : ALIGN(16) { *(.mem_activations) }
 .mem_core_stream (NOLOAD) : ALIGN(16) { *(.mem_core_stream) }
 .mem_expert_bank (NOLOAD) : ALIGN(16) { *(.mem_expert_bank) }
 .mem_kv_committed (NOLOAD) : ALIGN(16) { *(.mem_kv_committed) }
 .mem_engram_work (NOLOAD) : ALIGN(16) { *(.mem_engram_work) }
 .mem_pi_input (NOLOAD) : ALIGN(16) { *(.mem_pi_input) }
 .mem_head_stream (NOLOAD) : ALIGN(16) { *(.mem_head_stream) }
 .mem_sd_stage (NOLOAD) : ALIGN(16) { *(.mem_sd_stage) }
 .mem_journal_stage (NOLOAD) : ALIGN(16) { *(.mem_journal_stage) }
 .mem_journal_undo (NOLOAD) : ALIGN(16) { *(.mem_journal_undo) }
 .mem_journal_metadata (NOLOAD) : ALIGN(16) { *(.mem_journal_metadata) }
 .mem_other_state (NOLOAD) : ALIGN(16) { *(.mem_other_state) }
 . = 0x10000000;
 .cart_embedding (NOLOAD) : ALIGN(16) { *(.cart_embedding) }
 .cart_head (NOLOAD) : ALIGN(16) { *(.cart_head) }
 .cart_weights_pre_usb (NOLOAD) : ALIGN(16) { *(.cart_weights_pre_usb) }
 . = 0x13900000;
 .cart_weights_post_usb (NOLOAD) : ALIGN(16) { *(.cart_weights_post_usb) }
 /DISCARD/ : { *(.reginfo) *(.MIPS.abiflags) *(.pdr) *(.gnu.attributes) *(.comment) }
}
