"""Checked MIPS instruction words used by the two base overlays."""

EARLY_WORDS = {
    0x80001384: (0x3C07F0C0, 0x3C07F000),
    0x8001EC8C: (0x3C03F0C0, 0x3C03F000),
    0x800205B4: (0x3C03F0C0, 0x3C03F000),
    0x8002CE40: (0x3C04F0C0, 0x3C04F000),
    0x8001ED04: (0x00171C00, 0x3C020F3F),
    0x8001ED08: (0x8EC20004, 0x34428000),
    0x8001ED0C: (0x02E21025, 0x02028024),
    0x8001ED10: (0x00431025, 0x00171400),
    0x8002062C: (0x001E2C00, 0x3C020F3F),
    0x80020630: (0x8EE20004, 0x34428000),
    0x80020634: (0x03C21025, 0x02228824),
    0x80020638: (0x00451025, 0x001E1400),
    0x80001458: (0x24C60006, 0x24C6000E),
    0x8001EF54: (0x24C60006, 0x24C6000E),
    0x800216BC: (0x24C60006, 0x24C6000E),
    0x80025E28: (0x24C60006, 0x24C6000E),
    0x8002645C: (0x24C60006, 0x24C6000E),
    0x8002CC24: (0x24420006, 0x2442000E),
    0x8001ED5C: (0x02002825, 0x240500FC),
    0x8001ED60: (0x0C007968, 0x0C007018),
    0x80020684: (0x0C007FB8, 0x0C007440),
    0x80020688: (0x02202025, 0x240400FC),
    0x80083B18: (0x5DD25353, 0x5DD45353),
    0x80083B1C: (0x80800000, 0x80000000),
}

SYMBOLS = {
    "a_opening_load": 0x8003BCA0,
    "a_save_tuple": 0x80006F14,
}


def strip_patches(names, jal):
    """Return the expected and replacement words at each original address."""
    save_strip = jal(names["a_save_strip"]) ^ 0x04000000  # j, preserve projector ra
    fixed = {
        0x8002E6E8: (jal(SYMBOLS["a_opening_load"]), jal(names["a_init_strip"])),
        0x80005C94: (0x3C0D8056, 0x3C0D807F),  # non-tail fold uses current raw
        0x80005CB0: (0x25AD3240, 0x8DAD7000),
        0x80005F64: (0x3C0F8056, 0x3C0F807F),  # tail fold uses saved anchor
        0x80005F94: (0x25EF38A0, 0x8DEF7004),
        0x80006C60: (0x3C028056, 0x3C02807F),
        0x80006C64: (0x24513240, 0x8C517000),
        0x800070FC: (0x24423240, 0x8C427000),
        0x80006F0C: (0x3C038056, save_strip),
        0x80006F10: (0x00461025, 0),
    }

    # Unrolled invalidations keep the same cache instructions. s1 is live as
    # whole-strip base on all three paths, including initial first-slab clear.
    for start, count, offset in ((0x80006DEC, 8, 1248), (0x80006F9C, 7, 96), (0x8000710C, 7, 96)):
        for tile in range(count):
            address = start + tile * 16
            displacement = offset + tile * 96
            fixed[address] = (0x3C028056, 0x02201025)  # move v0,s1
            fixed[address + 4] = (0x24423240 + displacement, 0x24420000 + displacement)
    return fixed



# — t64-build (gpt-6.2-sol, medium)
