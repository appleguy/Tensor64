OUTPUT_FORMAT("elf32-bigmips")
OUTPUT_ARCH(mips)
ENTRY(_start)
SECTIONS
{
    .resident 0xA4001000 : AT(0) { KEEP(*(.resident)) }
    /* Resident includes its waits, outgoing branch and all delay slots. */
    ASSERT(SIZEOF(.resident) <= 0x300, "resident overlaps replaceable page")
    ASSERT((SIZEOF(.resident) % 8) == 0, "resident length is not DMA aligned")
    OVERLAY 0xA4001300 : NOCROSSREFS AT(0x300)
    {
        .page_a { KEEP(*(.page_a)) }
        .page_b { KEEP(*(.page_b)) }
        .page_c { KEEP(*(.page_c)) }
    }
    ASSERT(SIZEOF(.page_a) <= 0xD00, "page a exceeds IMEM")
    ASSERT(SIZEOF(.page_b) <= 0xD00, "page b exceeds IMEM")
    ASSERT(SIZEOF(.page_c) <= 0xD00, "page c exceeds IMEM")
    ASSERT((SIZEOF(.page_a) % 8) == 0, "page a length is not DMA aligned")
    ASSERT((SIZEOF(.page_b) % 8) == 0, "page b length is not DMA aligned")
    ASSERT((SIZEOF(.page_c) % 8) == 0, "page c length is not DMA aligned")
    ASSERT(page_a_entry == 0xA4001300, "page a entry moved")
    ASSERT(page_b_entry == 0xA4001300, "page b entry moved")
    ASSERT(page_c_entry == 0xA4001300, "page c entry moved")
    /DISCARD/ : { *(.MIPS.abiflags) *(.reginfo) *(.pdr) *(.gnu.attributes) }
}
