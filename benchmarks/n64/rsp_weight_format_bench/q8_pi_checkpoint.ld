/* Match the dense reference's physical payload starts, 0x2f800 and 0x4a000. */
SECTIONS {
    .q8_pi_slots 0x8002f000 (NOLOAD) : {
        *(.q8_pi_slots)
    }
}
INSERT BEFORE .bss;

ASSERT(SIZEOF(.q8_pi_slots) == 0x35000, "Q8 PI slot geometry changed");
