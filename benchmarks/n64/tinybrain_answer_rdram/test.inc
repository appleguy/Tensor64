static void rdram_pairs(void)
{
    const struct ahead_request a = {buffer, 30, 2};
    const struct ahead_request b = {band_extra.data + 512, 97, 3};
    ntensors = 0;
    compare_async = true;
    for (int failure = 0; failure < 3; ++failure) {
        reset(true);
        mock_finish_bad = failure == 1;
        if (failure == 2) {
            fault = BAD_JOIN;
            fault_at = 2;
        }
        memset(band_extra.lo, 0xa5, sizeof band_extra.lo);
        memset(band_extra.hi, 0xa5, sizeof band_extra.hi);
        memset(band_extra.data, 0xc1, sizeof band_extra.data);
        assert(!tb_dual_offer(a, b));
        assert(!measured_read(a.dst, a.lba, a.count, true));
        assert(pending.valid && !band_ready);
        now += 12;
        assert(tb_band_progress(false) == (failure == 2 ? -1 : 0));
        if (failure != 2) {
            assert(pi_live && band_pi_live && !band_ready && pi_count == 2);
            assert(!tb_band_progress(false)); /* local BUSY only */
            for (unsigned i = 0; i < a.count * 512; ++i)
                assert(buffer[i] == payload((a.lba - 17) * 512 + i));
            assert(tb_band_progress(true) == (failure == 1 ? -1 : 0));
        }
        assert(!pi_live && !band_pi_live);
        if (!failure) {
            assert(band_ready && !sd_live);
            for (unsigned i = 0; i < 512; ++i)
                assert(band_extra.data[i] == 0xc1);
            tb_band_copy(band_extra.data, buffer + 512);
            assert(!measured_read(b.dst, b.lba, b.count, true));
            assert(sd_starts == 2 && pi_count == 2 && !band_ready && !pending.valid);
            for (unsigned i = 0; i < 512; ++i)
                assert(band_extra.data[i] == payload((a.lba - 17) * 512 + 512 + i));
            for (unsigned i = 0; i < b.count * 512; ++i)
                assert(band_extra.data[512 + i] == payload((b.lba - 17) * 512 + i));
            const unsigned original_pi = pi_count;
            const unsigned original_sd = sd_starts;
            assert(totals.sectors == 5 && totals.calls == 2);
            assert(band_pi_launches == 1 && band_pi_bytes == 1536 && band_copy_count == 1);
            printf("handoff total_sd_bytes=2560 total_pi_bytes=2560 async_pi_bytes=1536 "
                   "retained_bytes=512 mock_pi_ticks=10 work=%llu tail=%llu window=%llu "
                   "cpu=%llu pi_lo=%llu pi_hi=%llu\n",
                   band_work, band_tail, band_window, band_cpu, band_pi_lo, band_pi_hi);
            assert(band_pi_lo <= band_pi_hi && band_cpu <= band_window);
            assert(pi_count == original_pi && sd_starts == original_sd);
        } else {
            assert(!band_ready && !pending.valid && fast_error);
            assert(measured_read(b.dst, b.lba, b.count, true) && !native);
        }
        for (unsigned i = 0; i < 64; ++i)
            assert(band_extra.lo[i] == 0xa5 && band_extra.hi[i] == 0xa5);
        for (unsigned i = 512 + b.count * 512; i < sizeof band_extra.data; ++i)
            assert(band_extra.data[i] == 0xc1);
        transport_cleanup_begin();
    }
    /* READY is destination-qualified. An unexpected callback must not present
       a completed payload as authoritative or start a new cart transaction. */
    reset(true);
    mock_finish_bad = 0;
    assert(!tb_dual_offer(a, b) && !measured_read(a.dst, a.lba, a.count, true));
    now += 12;
    assert(!tb_band_progress(false) && !tb_band_progress(true) && band_ready);
    assert(measured_read(b.dst, b.lba + 1, b.count, true));
    assert(!pending.valid && !band_ready && pi_count == 2 && sd_starts == 2);
    transport_cleanup_begin();
    reset(true);
    assert(!tb_dual_offer(a, b) && !measured_read(a.dst, a.lba, a.count, true));
    now += 12;
    assert(!tb_band_progress(false) && band_pi_live);
    assert(measured_read(b.dst, b.lba, b.count, true));
    assert(fast_error == FAST_PI && !pending.valid && pi_live && !native);
    transport_cleanup_begin();
    assert(!pi_live && !band_ready && pi_count == 2 && sd_starts == 2);
    compare_async = false;
}

static void test_stream(const char *shape)
{
    if (compare_async) {
        assert(!band_pi_live && !band_ready && band_pi_launches > 0);
        assert(band_pi_launches < totals.calls && band_pi_bytes <= totals.sectors * 512);
    }
    assert(pi_count == totals.calls - native);
    printf("rdram %s async=%u launches=%llu bytes=%llu retained_copies=%llu "
           "sd_checks=%llu pi_checks=%llu\n", shape, compare_async, band_pi_launches,
           band_pi_bytes, band_copy_count, band_sd_checks, band_pi_checks);
}
