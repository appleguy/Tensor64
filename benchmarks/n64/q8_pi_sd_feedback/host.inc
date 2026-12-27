int main(void)
{
    static const unsigned sectors[2][8] = {
        {4896,5152,5408,5664,5920,6176,6432,6688},
        {4896,17136,5152,17392,5408,17648,5664,17904},
    };
    const unsigned order[] = {2,2,2,2,0,0,0,2};
    unsigned transitions = 0, fragments = 0, first = 0, bytes = 0;
    uint32_t lba[EXPERTS];
    bool ok = true;
    for (unsigned e = 0; e < EXPERTS; ++e)
        lba[e] = 100000 + mixed_offsets[e];
    for (unsigned block = 0; block < BLOCKS; ++block) {
        ok &= adaptive(block) == (block == 1 || block == 2);
        for (unsigned pos = 0; pos < WINDOWS_PER_BLOCK; ++pos) {
            for (unsigned n = 1; n <= MIX_JOBS; ++n) {
                window_arm arm = feedback_arm("host", pos, n);
                uint32_t words[4 * MIX_JOBS] = {0};
                window_descriptors(&arm, words, lba);
                ok &= arm.pattern == order[pos] && arm.jobs == n && sd_cart(&arm) == 0x03700000;
                for (unsigned j = 0; j < MIX_JOBS; ++j) {
                    const uint32_t *d = words + j * 4;
                    if (j < n) {
                        window_page page = pages[arm.pattern][j];
                        ok &= page.expert < EXPERTS && page.page < oracle_pages[page.expert];
                        ok &= d[0] == 0xff5 && d[1] == 0x03700000 + j * PAGE_BYTES &&
                              d[2] == PAGE_BYTES && d[3] == 100000 + sectors[order[pos] != 0][j];
                    } else
                        ok &= !(d[0] | d[1] | d[2] | d[3]);
                }
            }
        }
    }
    for (unsigned n = 1; n <= MIX_JOBS; ++n)
        for (unsigned clean = 0; clean < 4; ++clean)
            for (unsigned ready = 0; ready <= n; ++ready) {
                feedback_state in = {n, clean};
                feedback_state fixed = feedback_after(in, ready, false);
                feedback_state next = feedback_after(in, ready, true);
                unsigned expected_n = ready < n ? (ready ? ready : 1) : n + (n < 8 && clean == 3);
                unsigned expected_clean = ready == n && n < 8 ? (clean + 1) % 4 : 0;
                ok &= fixed.n == 8 && fixed.clean == 0 &&
                      next.n == expected_n && next.clean == expected_clean;
                ++transitions;
            }
    for (unsigned b = 0; b < BANDS; ++b)
        for (unsigned left = BAND_BYTES; left;) {
            unsigned cart = PI_START + bytes;
            unsigned n = fragment_bytes(cart, left);
            if (!n || n > left || n > 65536 || n % 1024 || cart/PAGE_BYTES != (cart+n-1)/PAGE_BYTES)
                return EXIT_FAILURE;
            left -= n;
            bytes += n;
            ++fragments;
            first += b < FIRST_BANDS;
        }
    ok &= fragments == 43 && first == 29 && PI_START + bytes == 0x21f000;
    window_plan();
    REPORT("MIX,HOST_FEEDBACK,windows=%u,transitions=%u,fragments=%u,first=%u,ok=%d\n",
           WINDOWS, transitions, fragments, first, ok);
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
