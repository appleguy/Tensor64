/* Included in the accepted host fixture. Check both arms with the same
 * descriptor, launch and dispatch helpers used by the timed loop. */
static void test_prefix(void)
{
    for (unsigned arm = 0; arm < 4; ++arm) {
        pinned = arm == 1 || arm == 2;
        unsigned pi = 0, page = 0, sectors = 0, sent = 0;
        for (unsigned b = 0; b < DUO_BUNDLES; ++b) {
            unsigned skip = pinned && !b ? 256 : 0;
            unsigned jobs = skip ? 9 : 10;
            assert(job_base(b) == sent && job_base(b + 1) == sent + jobs);
            for (unsigned j = 0; j < jobs; ++j) {
                unsigned first = sd_sector(b, j), end = sd_sector(b, j + 1);
                assert(first == skip + (j ? 144 + 256 * (j - 1) : 0));
                assert(end - first == (j ? 256 : 144));
                sectors += end - first;
            }
            assert(sd_sector(b, jobs) == 2448);
            for (unsigned i = 0; i < BANDS; ++i) {
                unsigned at = chain_band_begin(i), end = at + band_size(i);
                unsigned head = sent;
                for (unsigned available = skip; available * SECTOR_BYTES < end; ++head)
                    available += head == sent ? 144 : 256;
                assert(band_fence(b, end) == head);
                while (at < end) {
                    unsigned cart = pi_source(b, at);
                    unsigned n = burst_size(cart, end - at);
                    assert(n && n == burst_size(CART_SCRATCH + at, end - at));
                    if (at < skip * SECTOR_BYTES) {
                        assert(cart == PREFIX_CART + at && at + n <= PI_PAGE);
                        page += n;
                    } else {
                        assert(cart == CART_SCRATCH + at);
                    }
                    at += n;
                    ++pi;
                }
            }
            unsigned head = sent + 8;
            sent += jobs;
            assert(next_expert(sent) == b + 1);
            if (b + 1 == DUO_BUNDLES)
                break;
            assert(!release_jobs(b, head - 1, 2448, sent));
            assert(!release_jobs(b, head, 1423, sent));
            assert(release_jobs(b, head, 1424, sent) == 6);
            assert(!release_jobs(b, head, 2447, sent + 6));
            assert(release_jobs(b, sent, 2448, sent + 6) == 4);
            assert(release_jobs(b + 1, sent, 2448, sent + 6) == 4);
        }
        assert(sent == (pinned ? 39 : 40) && !release_jobs(3, sent, 2448, sent));
        assert(pi == 148 && page == (pinned ? 131072 : 0));
        assert(sectors * SECTOR_BYTES + page == 4 * SD_BYTES);
        printf("SDOV,HOST_PREFIX,arm=%u,jobs=%u,sectors=%u,pi=%u,page_bytes=%u,head=8,ack=1424/2448\n",
               arm, sent, sectors, pi, page);
    }
}
