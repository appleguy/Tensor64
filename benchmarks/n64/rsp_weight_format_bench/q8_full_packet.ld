/* Use identical VR4300 instruction-cache indices in both reducer arms. */
SECTIONS {
    .q8_full_packet_slices (ALIGN(0x4000) + 0x400) : {
        KEEP(*(.q8_full_packet.run_pipe_slices))
    }
    .q8_full_packet_biased (ALIGN(0x4000) + 0x400) : {
        KEEP(*(.q8_full_packet.run_pipe_packet))
    }
}
INSERT AFTER .rodata;
