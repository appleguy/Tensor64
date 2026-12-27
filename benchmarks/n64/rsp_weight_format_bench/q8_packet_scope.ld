/* Equal instruction-cache indices for each mutually exclusive F/C pair. */
SECTIONS {
    .q8_packet_scope_ref_f 0x80094400 : { KEEP(*(.q8_full_packet.run_pipe_fast)) }
    .q8_packet_scope_ref_c 0x80098400 : { KEEP(*(.q8_full_packet.run_pipe_packet)) }
    .q8_packet_scope_f 0x8009c400 : { KEEP(*(.q8_full_packet.run_scope_fast)) }
    .q8_packet_scope_c 0x800a0400 : { KEEP(*(.q8_full_packet.run_scope_return)) }
}
INSERT AFTER .rodata;
