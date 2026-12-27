/* Use a stock firmware read for each poison stripe. Reject a source
 * with a sector that equals its final byte-for-byte witness. */
static bool mixed_find_poison(void)
{
    const uint8_t *a = mixed_oracle[0];
    for (unsigned from = 1; from + MIX_SLAB <= oracle_pages[0] * PAGE_SECTORS; ++from) {
        bool distinct = true;
        for (unsigned expert = 0; expert < EXPERTS && distinct; ++expert) {
            for (unsigned s = 0; s < oracle_pages[expert] * PAGE_SECTORS; ++s) {
                if (!memcmp(a + (from + s % MIX_SLAB) * MIX_SECTOR,
                            mixed_oracle[expert] + s * MIX_SECTOR, MIX_SECTOR)) {
                    distinct = false;
                    break;
                }
            }
        }
        if (distinct) {
            mixed_poison = from;
            return true;
        }
    }
    return false;
}

static bool window_readback(const window_arm *arm, bool prefill, unsigned *bad, unsigned *guard)
{
    enum { STRIPE = MIX_SLAB * MIX_SECTOR };
    for (unsigned job = 0; job < arm->jobs; ++job) {
        window_page p = pages[arm->pattern][job];
        for (unsigned off = 0; off < PAGE_BYTES; off += STRIPE) {
            const uint32_t cart = 0x10000000u + sd_cart(arm) + job * PAGE_BYTES + off;
            if (prefill && !(mixed_fw_wait() &&
                    mixed_write(MIX_FW_ARG0, mixed_lba[0] + mixed_poison) &&
                    mixed_write(MIX_FW_ARG1, 0) && mixed_write(MIX_FW_STATUS, 'I') &&
                    mixed_fw_wait() && mixed_write(MIX_FW_ARG0, cart) &&
                    mixed_write(MIX_FW_ARG1, MIX_SLAB) && mixed_write(MIX_FW_STATUS, 's') &&
                    mixed_fw_wait()))
                return false;
            const uint8_t *want = prefill ? mixed_oracle[0] + mixed_poison * MIX_SECTOR :
                mixed_oracle[p.expert] + p.page * PAGE_BYTES + off;
            for (unsigned i = 0; i < STRIPE; ++i)
                mixed_slab[i] = want[i] ^ 0xff;
            memset(mixed_slab - MIX_GUARD, 0x5a, MIX_GUARD);
            memset(mixed_slab + STRIPE, 0xa5, MIX_GUARD);
            if (!mixed_dma(mixed_slab, cart, STRIPE, true))
                return false;
            for (unsigned i = 0; i < STRIPE; ++i)
                *bad += mixed_slab[i] != want[i];
            for (int i = 0; i < MIX_GUARD; ++i) {
                *guard += mixed_slab[i-MIX_GUARD] != 0x5a;
                *guard += mixed_slab[STRIPE+i] != 0xa5;
            }
        }
    }
    return !*bad && !*guard;
}
