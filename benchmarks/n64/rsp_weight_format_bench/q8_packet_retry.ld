/* Keep the biased reducer at the full-packet fixture's address and cache index. */
SECTIONS {
    .q8_full_packet_biased 0x80098400 : {
        KEEP(*(.q8_full_packet.run_pipe_packet))
    }
}
INSERT AFTER .rodata;
