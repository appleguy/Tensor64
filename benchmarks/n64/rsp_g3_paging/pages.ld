OUTPUT_ARCH(mips)
OUTPUT_FORMAT("elf32-bigmips")
ENTRY(_start)
SECTIONS {
  .resident 0xA4001000 : AT(0) { *(.resident) }
  ASSERT(SIZEOF(.resident) <= 0x200, "resident overlaps page window")
  ASSERT((SIZEOF(.resident) % 8) == 0, "resident DMA alignment")
  OVERLAY 0xA4001200 : NOCROSSREFS AT(0x200) {
    .page_generic { *(.page_generic) }
    .page_cached { *(.page_cached) }
    .page_wide { *(.page_wide) }
  }
  ASSERT(SIZEOF(.page_generic) <= 0xe00, "generic image overflow")
  ASSERT(SIZEOF(.page_cached) <= 0xe00, "cached page overflow")
  ASSERT(SIZEOF(.page_wide) <= 0xe00, "wide page overflow")
  ASSERT((SIZEOF(.page_generic) % 8) == 0, "generic DMA alignment")
  ASSERT((SIZEOF(.page_cached) % 8) == 0, "cached DMA alignment")
  ASSERT((SIZEOF(.page_wide) % 8) == 0, "wide DMA alignment")
  ASSERT(SIZEOF(.page_cached) + SIZEOF(.page_wide) > 4096, "specialized live code must exceed IMEM")
  ASSERT(page_generic_entry == 0xA4001200, "generic entry mismatch")
  ASSERT(page_cached_entry == 0xA4001200, "cached entry mismatch")
  ASSERT(page_wide_entry == 0xA4001200, "wide entry mismatch")
  /DISCARD/ : { *(.MIPS.abiflags) *(.reginfo) *(.pdr) *(.gnu.attributes) }
}
