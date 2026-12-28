enum { STRIPE = 32, GROUPS = COLS / GROUP };
_Static_assert(STRIPE % 2 == 0 && ROWS % STRIPE == 0, "complete row stripes");

/* All three formats retain each LE half and its following 32 signed codes. */
static unsigned block_offset(char impl, unsigned row, unsigned group)
{
    const unsigned tile = impl == 'b' ? STRIPE : impl == 'p' ? 2 : 1;
    return ((row / tile * GROUPS + group) * tile + row % tile) * BLOCK;
}

/* Generate the exact bytes of an offline packed band into the only work arena. */
static void prepare_layout(char impl)
{
    for (unsigned r = 0; r < ROWS; ++r)
        for (unsigned g = 0; g < GROUPS; ++g) {
            uint8_t *dst = current.vox + block_offset(impl, r, g);
            const unsigned src = (r * GROUPS + g) * BLOCK;
            for (unsigned j = 0; j < BLOCK; ++j)
                dst[j] = payload_byte(src+j, false);
        }
}
