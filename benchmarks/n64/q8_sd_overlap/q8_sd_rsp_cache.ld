/* Supplement libdragon's n64.ld. Keep the normal .text and all helpers
 * before both variants. Verify the disjoint color against the linked path. */
SECTIONS
{
    .q8_trial_clear ALIGN(0x4000) + (DEFINED(q8_clear_index) ? q8_clear_index : 0x1000) :
    {
        KEEP(*(.t64_q8_clear))
    }
    .q8_trial_alias (rsp_load_data + (DEFINED(q8_alias_distance) ? q8_alias_distance : 0x18000) - 0x140) :
    {
        KEEP(*(.t64_q8_alias))
    }
}
INSERT AFTER .text;
