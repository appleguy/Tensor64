static void run_expert(bool q6)
{
    const int layer = q6 ? 0 : 1;
    layers[layer].gate = E_GATE;
    layers[layer].up = E_UP;
    layers[layer].down = E_DOWN;
    expert_down6 = q6;
    float control[D];
    const uint64_t scratch0 = launches[SCRATCH];
    const uint64_t pi0 = pi_calls, sd0 = sd_calls, fills0 = resident_fills;
    uint64_t calls = 0, bytes = 0;
    for (int arm = 0; arm < 2; ++arm) {
        projection_landing = 0;
        model_overlap = arm;
        for (int i = 0; i < D; ++i)
            tile[0].x[i] = ((i * 7) % 41 - 20) * 0x1p-6f;
        tile[0].ffn.ids[0] = 0;
        tb_v8_prepare(tile[0].x, D, &gate_input[0]);
        const uint64_t start = pi_calls, before = pi_B;
        assert(!expert(&layers[layer], 0, 1));
        assert(pending.state == EMPTY && !active && !cached);
        if (!arm) {
            memcpy(control, tile[0].ffn.result[0], sizeof control);
            calls = pi_calls - start;
            bytes = pi_B - before;
        } else {
            assert(!memcmp(control, tile[0].ffn.result[0], sizeof control));
            assert(pi_calls - start == calls && pi_B - before == bytes);
        }
    }
    assert(pi_calls - pi0 == sd_calls - sd0 && resident_fills == fills0);
    assert(launches[SCRATCH] > scratch0);
    printf("expert q6=%d callbacks=%"PRIu64" bytes=%"PRIu64" async_scratch=%"PRIu64"\n",
           q6, calls, bytes, launches[SCRATCH] - scratch0);
}

static void fault_case(unsigned kind)
{
    fast_error = 0;
    cleanup_blocked = false;
    restored = true;
    fail_sd = fail_pi = fail_timeout = false;
    assert(resident_bind(BASE, TB_GGUF_BYTES, RESIDENT_GRANT_START, RESIDENT_GRANT_END));
    const struct resident_span *pin = &resident_map[0];
    const struct ahead_request a = {buffer, BASE + 11, 4};
    const struct ahead_request b = {band_extra.data, BASE + pin->sector, pin->count};
    model_overlap = true;
    memset(band_extra.lo, 0xa5, sizeof band_extra.lo);
    memset(band_extra.hi, 0xa5, sizeof band_extra.hi);
    memset(band_extra.data, 0xc1, sizeof band_extra.data);
    if (kind == 2) {
        assert(!synthetic_sectors(b.lba,b.dst,b.count)); /* prime the hit */
        assert(resident_live[0]);
        memset(band_extra.data,0xc1,sizeof band_extra.data);
    }
    assert(!tb_dual_offer(a,b) && !synthetic_sectors(a.lba,a.dst,a.count));
    assert(pending.kind == (kind == 2 ? RESIDENT_HIT : RESIDENT_FILL));
    assert(resident_live[0] == (kind == 2));
    hold_sd_once = kind != 2;
    const uint64_t count = pi_calls, submitted = sd_calls;
    if (kind != 2) {
        assert(!tb_band_progress(false,false) && pending.state == SD_PENDING);
        assert(!resident_live[0]);
    }
    fail_sd = kind == 0;
    fail_timeout = kind == 3;
    const int rc = tb_band_progress(false,false);
    if (kind == 0) {
        assert(rc && fast_error == FAST_SD && pi_calls == count);
    } else if (kind == 3) {
        assert(!rc && active && pending.state == SD_PENDING);
        assert(!tb_band_progress(true,false));
        assert(synthetic_sectors(b.lba,b.dst,b.count) && pi_calls == count);
    } else {
        assert(!rc && mock_pi_live && pending.state == PI_OWNED);
        assert(resident_live[0] == (kind == 2));
        assert(!tb_band_progress(false,false) && mock_pi_live); /* local busy only */
        assert(pi_calls == count);
        if (kind == 5) {
            assert(synthetic_sectors(b.lba,b.dst,b.count) && fast_error == FAST_PI);
        } else {
            fail_pi = kind <= 2;
            assert((tb_band_progress(true,false)!=0) == fail_pi);
            if (kind == 4) {
                assert(resident_live[0] && pending.state == RAM_READY);
                assert(synthetic_sectors(b.lba, (uint8_t *)b.dst + 512, b.count));
            }
        }
    }
    assert(fast_error && pending.state == EMPTY && !resident_live[0] && !mock_pi_live);
    assert(synthetic_sectors(b.lba,b.dst,b.count));
    assert(sd_calls == submitted);
    transport_cleanup_begin();
    transport_cleanup_end();
    assert(cleanup_blocked == (kind == 3));
    assert(restored == (kind != 3));
    for (unsigned i=0;i<64;++i)
        assert(band_extra.lo[i]==0xa5 && band_extra.hi[i]==0xa5);
    if (kind != 4 && kind != 5)
        for (unsigned i=0;i<sizeof band_extra.data;++i)
            assert(band_extra.data[i]==0xc1);
    if (kind == 3) {
        fail_timeout = false;
        uint32_t status;
        assert(sc_idle(&status) && !active);
        /* Clear only the fixture's emulated external owner. */
        drain_pending = false;
    }
}

int main(void)
{
    arena=malloc(RESIDENT_GRANT_END-RESIDENT_GRANT_START);
    assert(arena);
    memset(arena,0xce,RESIDENT_GRANT_END-RESIDENT_GRANT_START);
    memset(band_extra.lo,0xa5,sizeof band_extra.lo);
    memset(band_extra.hi,0xa5,sizeof band_extra.hi);
    assert(!resident_bind(BASE,TB_GGUF_BYTES,RESIDENT_GRANT_START+512,RESIDENT_GRANT_END));
    traverse(0,true,"scalar-control");
    traverse(1,true,"scalar-control");
    assert(scratch_mask==3);
    assert(resident_bind(BASE,TB_GGUF_BYTES,RESIDENT_GRANT_START,RESIDENT_GRANT_END));
    traverse(0,false,"cold-prompt");
    const unsigned stored=fills();
    assert(stored==262 && launches[RESIDENT_FILL] > 0);
    const uint64_t cp = paired_launches;
    const uint64_t sd0=sd_B, pi0=pi_B, hit0=launches[RESIDENT_HIT];
    traverse(0,false,"warm-prompt");
    assert(fills()==stored && resident_hits==stored);
    assert(pi_B-pi0==21149184 && sd_B-sd0==3584);
    assert(launches[RESIDENT_HIT] > hit0);
    if (TB_INTEGRATED_PAIR) assert(cp > 0 && paired_launches > cp);
    traverse(1,false,"warm-single");
    assert(resident_sectors*512 == pi_B-pi0-(sd_B-sd0));
    run_expert(false);
    run_expert(true);
    for (unsigned i=0;i<64;++i)
        assert(band_extra.lo[i]==0xa5 && band_extra.hi[i]==0xa5);
    printf("async scratch=%"PRIu64" fill=%"PRIu64" hit=%"PRIu64" paired_q4=%"PRIu64
           " bytes_scratch=%"PRIu64" bytes_fill=%"PRIu64" bytes_hit=%"PRIu64
           " copies=%"PRIu64" exact_words=%u\n",
           launches[SCRATCH],launches[RESIDENT_FILL],launches[RESIDENT_HIT],paired_launches,
           launch_bytes[SCRATCH],launch_bytes[RESIDENT_FILL],launch_bytes[RESIDENT_HIT],
           copy_count,values_checked);
    assert(resident_bind(BASE,TB_GGUF_BYTES,RESIDENT_GRANT_START,RESIDENT_GRANT_END));
    value_stripe32 = 1;
    tb_v8_value_lut(value_lut);
    traverse(0,false,"cold-stripe32");
    traverse(0,false,"warm-stripe32");
    value_stripe32 = 0;
    for (unsigned fault=0;fault<6;++fault)
        fault_case(fault);
    free(arena);
    puts("faults sd_partial=closed pi_fill=closed pi_hit=closed sd_timeout=fenced wrong_ready_dst=closed early_callback=closed guards=ok");
    puts("TBI_HOST_OK");
}
