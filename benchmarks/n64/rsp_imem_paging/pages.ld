OUTPUT_FORMAT("elf32-bigmips")
OUTPUT_ARCH(mips)
ENTRY(_start)
SECTIONS
{
    .resident 0xA4001000 : AT(0) { KEEP(*(.resident)) }
    /* Resident includes its waits, outgoing branch and all delay slots. */
    ASSERT(SIZEOF(.resident) <= 0x100, "resident overlaps replaceable page")
    ASSERT((SIZEOF(.resident) % 8) == 0, "resident length is not DMA aligned")
    OVERLAY 0xA4001100 : NOCROSSREFS AT(0x100)
    {
        .page_a { KEEP(*(.page_a)) }
        .page_b { KEEP(*(.page_b)) }
    }
    ASSERT(SIZEOF(.page_a) <= 0xF00, "page a exceeds IMEM")
    ASSERT(SIZEOF(.page_b) <= 0xF00, "page b exceeds IMEM")
    ASSERT((SIZEOF(.page_a) % 8) == 0, "page a length is not DMA aligned")
    ASSERT((SIZEOF(.page_b) % 8) == 0, "page b length is not DMA aligned")
    ASSERT(page_a_entry == 0xA4001100, "page a entry moved")
    ASSERT(page_b_entry == 0xA4001100, "page b entry moved")
    /DISCARD/ : { *(.MIPS.abiflags) *(.reginfo) *(.pdr) *(.gnu.attributes) }
}
