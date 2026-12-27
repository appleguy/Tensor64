/* Preserve the retry reducer. Use the unused pre-reducer gap for the untimed
 * oracle, which prepares every element before the first sweep. */
SECTIONS {
    .q8_packet_layout_oracle 0x80098000 (NOLOAD) : {
        KEEP(*(.bss.pipe_expected))
    }
    ASSERT(SIZEOF(.q8_packet_layout_oracle) == 0x400, "packet oracle extent changed")
    .q8_full_packet_biased 0x80098400 : {
        KEEP(*(.q8_full_packet.run_pipe_packet))
    }
}
INSERT AFTER .rodata;
