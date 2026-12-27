int main(void)
{
    const unsigned expected[] = {4896, 7344, 9792, 12496, 5152, 7600, 10048, 12240};
    const unsigned phase[] = {196,196,430,430,430,430,196,196};
    const bool placement[] = {false,true,true,false,false,true,true,false};
    unsigned fragments = 0, scored = 0, first = 0, bytes = 0;
    uint32_t lba[EXPERTS];
    bool ok = sizeof(vi_arms) / sizeof(vi_arms[0]) == 8;
    for (unsigned e = 0; e < EXPERTS; ++e)
        lba[e] = 100000 + mixed_offsets[e];
    for (unsigned pass = 0; pass < 8; ++pass) {
        const vi_arm *arm = &vi_arms[pass];
        uint32_t words[4 * MIX_JOBS] = {0};
        window_descriptors(&arm->sd, words, lba);
        ok &= arm->target == phase[pass] && arm->high == placement[pass] && arm->sd.jobs == 8;
        for (unsigned i = 0; i < 8; ++i) {
            window_page p = pages[arm->sd.pattern][i];
            const uint32_t *d = words + 4 * i;
            ok &= p.page < oracle_pages[p.expert];
            ok &= d[0] == 0xff5 && d[1] == 0x03700000 + i * 131072 &&
                  d[2] == 131072 && d[3] == 100000 + expected[i];
        }
        for (unsigned b = 0; b < BANDS; ++b) {
            unsigned lo = pi_phys(b, arm->high);
            ok &= lo >= ARENA_PHYS + 16 && lo + BAND_BYTES + 16 <= ARENA_END && lo % 2048 == 0;
            if (b < 4)
                ok &= lo == 0x80000 + b * 0xe000 + (arm->high ? 0x100000 : 0);
            if (b >= 8)
                ok &= pi_phys(b, false) == pi_phys(b, true);
            for (unsigned a = 0; a < b; ++a) {
                unsigned other = pi_phys(a, arm->high);
                ok &= other + BAND_BYTES + 32 <= lo || lo + BAND_BYTES + 32 <= other;
            }
        }
    }
    for (unsigned b = 0; b < BANDS; ++b) {
        for (unsigned remaining = BAND_BYTES; remaining;) {
            unsigned cart = PI_START + bytes;
            unsigned n = fragment_bytes(cart, remaining);
            if (!n || n > remaining || n > 65536 || n % 1024 ||
                cart/131072 != (cart+n-1)/131072)
                return EXIT_FAILURE;
            bytes += n;
            remaining -= n;
            ++fragments;
            scored += b < 4;
            first += b < FIRST_BANDS;
        }
    }
    ok &= fragments == 43 && scored == 5 && first == 29 && PI_START + bytes == 0x21f000;
    window_plan();
    REPORT("MIX,HOST_PLAN,cases=8,jobs=64,fragments=%u,first=%u,scored=%u,pi_bytes=%u,ok=%d\n",
           fragments, first, scored, bytes, ok);
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
