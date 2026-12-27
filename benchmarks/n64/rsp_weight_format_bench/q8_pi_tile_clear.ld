/* Keep the one-ahead reducer in the main cached load segment, at its own
 * instruction-cache color. The period script still fixes the PI slots. */
PROVIDE(q8_pi_reduce_gap = 0x80);
SECTIONS {
    /* Leave the SP interrupt handler's indexed lines clear as well. */
    .q8_pi_reduce_clear (ALIGN(32) + q8_pi_reduce_gap) : {
        KEEP(*(.q8_pi_reduce_clear))
    }
}
INSERT AFTER .rodata;
