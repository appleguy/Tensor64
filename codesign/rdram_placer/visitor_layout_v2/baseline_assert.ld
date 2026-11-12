/* Generated, linked-ELF bound: no implicit heap relocation. */
SECTIONS {
  .t64_layout_check 0 (INFO) : {
    PROVIDE(__t64_expected_static_end = 0x80197588);
  }
} INSERT AFTER .bss;
ASSERT(__bss_end == 0x80197588, "visitor static prefix moved; re-run ledger/solver");
