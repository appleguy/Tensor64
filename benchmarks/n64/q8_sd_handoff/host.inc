static void test_prefix(void)
{
    assert(CART_SCRATCH == 0x02d20000 && CART_SCRATCH + SD_BYTES == 0x02e52000);
    assert(CART_SCRATCH % PI_PAGE == 0 && CART_SCRATCH + SD_BYTES < EARLY_CART);
    static const unsigned bases[][5] = {{0,10,20,30,40},{8,18,28,38,48},{8,16,24,34,44}};
    unsigned pieces = 0;
    for (unsigned band = 0; band < 32; ++band) {
        unsigned cart = 0x87000 + band * 52224;
        unsigned room = PI_PAGE - cart % PI_PAGE;
        pieces += 1 + (room < 52224);
    }
    assert(pieces == 43);
    for (unsigned arm = 0; arm < sizeof(handoff_modes) / sizeof(handoff_modes[0]); ++arm) {
        handoff_mode = handoff_modes[arm];
        hot_ready = handoff_mode == HIT;
        assert(!hot_ready || pi_source(2, 0) == CART_SCRATCH);
        for (unsigned e = 0; e <= DUO_BUNDLES; ++e)
            assert(job_base(e) == bases[handoff_mode][e]);
        unsigned pi = 0;
        for (unsigned e = 0; e < DUO_BUNDLES; ++e) {
            const unsigned jobs = job_base(e + 1) - job_base(e);
            assert(sd_sector(e, 0) == hot_sectors(e));
            assert(sd_sector(e, jobs) == 2448);
            for (unsigned j = 0; j < jobs; ++j)
                assert(sd_sector(e, j + 1) - sd_sector(e, j) == (j == 0 ? 144 : 256));
            for (unsigned b = 0; b < BANDS; ++b) {
                const unsigned start = chain_band_begin(b), end = start + band_size(b);
                const unsigned fence = band_fence(e, end);
                assert(fence <= job_base(e + 1));
                if (!hot_sectors(e) || end > hot_sectors(e) * SECTOR_BYTES) {
                    assert(sd_sector(e, fence - job_base(e)) * SECTOR_BYTES >= end);
                    assert(sd_sector(e, fence - job_base(e) - 1) * SECTOR_BYTES < end);
                } else {
                    assert(fence == EARLY_JOBS);
                }
                for (unsigned off = start; off < end;) {
                    unsigned cart = pi_source(e, off);
                    bool routed = hot_ready && e < 2 && off < 2 * PI_PAGE;
                    assert(cart == (routed ? EARLY_CART + (2 * (off / PI_PAGE) + e) * PI_PAGE + off % PI_PAGE
                                           : CART_SCRATCH + off));
                    unsigned n = burst_size(cart, end - off);
                    assert(n && n <= end - off && n == burst_size(CART_SCRATCH + off, end - off));
                    off += n;
                    ++pi;
                }
            }
            if (e + 1 < DUO_BUNDLES) {
                const unsigned next = job_base(e + 1), head = job_base(e) + 8;
                const unsigned prefix = job_base(e + 2) - next - 4;
                assert(!release_jobs(e, head - 1, 1424, next));
                assert(!release_jobs(e, head, 1423, next));
                assert(release_jobs(e, head, 1424, next) == prefix);
                assert(!release_jobs(e, head, 2447, next + prefix));
                assert(release_jobs(e, head, 2448, next + prefix) == 4);
            }
        }
        assert(pi == 148);
    }
    assert(early_offsets[0] == 4896 && early_offsets[3] == 7600 && early_offsets[7] + EARLY_SECTORS == EARLY_LAST);
    puts("SDOV,HOST_HANDOFF,arms=6,terminals=40/48/44/44/48/40,early_pi=43,demand_pi=148,releases=7,ok=1");
}
