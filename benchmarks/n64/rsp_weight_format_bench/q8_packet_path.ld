/* Common instruction-cache indices for the three mutually exclusive reducers. */
SECTIONS {
    .q8_packet_path_fast 0x80094400 : {
        KEEP(*(.q8_full_packet.run_pipe_fast))
    }
    .q8_packet_path_return 0x80098400 : {
        KEEP(*(.q8_full_packet.run_pipe_packet))
    }
    .q8_packet_path_deferred 0x8009c400 : {
        KEEP(*(.q8_full_packet.run_pipe_deferred))
    }
}
INSERT AFTER .rodata;
