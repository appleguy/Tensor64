int main(void)
{
    static const unsigned expected[3][8] = {
        {4896,5152,5408,5664,5920,6176,6432,6688},
        {4896,7344,9792,12496,5152,7600,10048,12240},
        {4896,17136,5152,17392,5408,17648,5664,17904},
    };
    static const unsigned order[] = {0,1,2,2,1,0,0,1,2,2,1,0};
    unsigned jobs = 0, fragments = 0, first = 0, bytes = 0;
    uint32_t lba[EXPERTS];
    for (unsigned e = 0; e < EXPERTS; ++e)
        lba[e] = 100000u + mixed_offsets[e];
    bool ok = sizeof(arms) / sizeof(arms[0]) == 12;
    for (unsigned pass = 0; pass < 12; ++pass) {
        const unsigned n = 7 + (pass >= 3 && pass <= 8);
        const unsigned cart = n == 7 ? 0x03720000 : 0x03700000;
        uint32_t words[4 * MIX_JOBS] = {0};
        window_descriptors(&arms[pass], words, lba);
        ok &= arms[pass].jobs == n && arms[pass].pattern == order[pass];
        for (unsigned j = 0; j < n; ++j) {
            const uint32_t *d = words + 4 * j;
            window_page page = pages[arms[pass].pattern][j];
            ok &= page.expert < EXPERTS && page.page < oracle_pages[page.expert];
            ok &= d[0] == 0xff5 && d[1] == cart + j * 131072 &&
                  d[2] == 131072 && d[3] == 100000u + expected[order[pass]][j];
        }
        jobs += n;
    }
    for (unsigned band = 0; band < BANDS; ++band) {
        unsigned remaining = BAND_BYTES;
        while (remaining) {
            unsigned cart = PI_START + bytes;
            unsigned n = fragment_bytes(cart, remaining);
            ok &= n && n <= remaining && n <= 65536 &&
                  cart/131072 == (cart+n-1)/131072 && n % 1024 == 0;
            if (!ok)
                return EXIT_FAILURE;
            remaining -= n;
            bytes += n;
            ++fragments;
            first += band < FIRST_BANDS;
        }
    }
    ok &= fragments == 43 && first == 29 && PI_START + bytes == 0x21f000 && jobs == 90;
    window_plan();
    REPORT("MIX,HOST_PLAN,cases=12,jobs=%u,fragments=%u,first=%u,pi_bytes=%u,ok=%d\n",
           jobs, fragments, first, bytes, ok);
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
