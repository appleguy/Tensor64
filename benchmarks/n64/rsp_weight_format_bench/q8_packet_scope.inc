/* Ordinary tiles, with the real unsplit next-band transfer moved outside or
 * inside the consumer. Both paths use the accepted C checkpoint (zero here). */
static const unsigned scope_bands[] = {3, 8};

static unsigned scope_check_logits(unsigned band, int winner)
{
    const float *expected = pipe_expected[band % 2];
    unsigned errors = 0;
    int best = 0;
    for (int row = 0; row < ROWS; ++row) {
        errors += float_bits(pipe_logits[band][row]) != float_bits(expected[row]);
        if (expected[row] > expected[best])
            best = row;
    }
    return errors + (winner != best);
}

static bool scope_check_tiles(const scope_tile *samples, const reduce_ticks *ticks, bool active)
{
    uint32_t previous = ticks->start;
    for (unsigned i = 0; i < sizeof(scope_tiles) / sizeof(scope_tiles[0]); ++i) {
        const scope_tile *s = &samples[i];
        const uint32_t marks[] = {
            s->lo, s->in_hi, s->launch_hi, s->reduce_hi, s->wait_hi, s->out_hi, s->hi,
        };
        if (((s->pi_in | s->pi_out) & 4u) || (!active && ((s->pi_in | s->pi_out) & 3u)))
            return false;
        for (unsigned m = 0; m < sizeof(marks) / sizeof(marks[0]); ++m) {
            if (marks[m] - ticks->start < previous - ticks->start ||
                marks[m] - ticks->start > ticks->end - ticks->start)
                return false;
            previous = marks[m];
        }
    }
    return true;
}

static bool scope_run(unsigned pass, const char *arm, unsigned band, const pipe_plan *plans,
                      bool instrumented)
{
    const bool active = arm[1] == '1';
    const bool fast = arm[0] == 'f';
    const char *kind = instrumented ? "scope" : "ref";
    pipe_packet_reducer lean = fast ? run_pipe_fast : run_pipe_packet;
    pipe_scope_reducer scoped = fast ? run_scope_fast : run_scope_return;
    scope_tile samples[sizeof(scope_tiles) / sizeof(scope_tiles[0])] = {0};
    pipe_band producer = {0}, incoming = {0};
    reduce_ticks ticks = {0};
    unsigned long stack = 0;
    int winner = -1;
    bool ok = true;

    memset(pipe_slots, 0xa5, sizeof(pipe_slots));
#ifdef __mips__
    data_cache_hit_writeback_invalidate(pipe_slots, sizeof(pipe_slots));
    const bool pi_irq = (*(volatile uint32_t *)0xa430000cu & 0x10u) != 0;
    set_PI_interrupt(0);
    pipe_profile profile = {0};
    const bool armed = pipe_profile_enter(&profile);
    ok = armed;
#endif
    const pipe_chunk *next = &plans[band + 1].chunks[0];
    ok = ok && launch_chunk(band, &plans[band].chunks[0], true, &producer.transfer[0]) &&
         finish_band(band, &plans[band], &producer) &&
         launch_chunk(band + 1, next, true, &incoming.transfer[0]);
    if (ok && !active)
        ok = join_chunk(band + 1, next, &incoming.transfer[0]);
    if (ok) {
#ifdef __mips__
        __asm__ volatile("move %0,$sp" : "=r"(stack));
#endif
        const pipe_payload *payload = &pipe_slots[band % 2].payload;
        if (instrumented)
            winner = scoped(payload, pipe_logits[band], &ticks, 0, NULL, samples);
        else
            winner = lean(payload, pipe_logits[band], &ticks, 0, NULL);
        if (active)
            ok = join_chunk(band + 1, next, &incoming.transfer[0]);
    }

#ifdef __mips__
    uint32_t sp_status = *SP_STATUS, pi_status = *PI_STATUS;
    if (pi_status & 7u) {
        *PI_STATUS = 3;
        MEMORY_BARRIER();
    }
    bool restored = pipe_profile_leave(&profile);
    if (!restored)
        pipe_profile_recover();
    while (t64_pi_read() != profile_boot)
        pipe_profile_recover();
    set_PI_interrupt(pi_irq);
    data_cache_hit_invalidate(pipe_slots, sizeof(pipe_slots));
    bool profile_ok = armed && restored &&
                      (!profile_supported || (profile.fast_end >> 16) == 0x5b06);
    ok &= profile_ok && !(pi_status & 7u) && break_status_ok(sp_status, false) &&
          get_interrupts_state() == INTERRUPTS_ENABLED &&
          (*(volatile uint32_t *)0xa430000cu & 1u) != 0;
    REPORT("Q8SCOPE,PROFILE,pass=%u,band=%u,run=%s,mode=%s,boot=0x%08lx,data=0x%08lx,"
           "restored=0x%08lx,fast_on=0x%08lx,fast_end=0x%08lx,fast_off=0x%08lx,ok=%d\n",
           pass, band, kind, pipe_profile_mode(), (unsigned long)profile_boot,
           (unsigned long)profile.data, (unsigned long)profile.restored,
           (unsigned long)profile.fast_on, (unsigned long)profile.fast_end,
           (unsigned long)profile.fast_off, profile_ok);
#endif
    const unsigned bytes = check_pipe_slot(0, false) + check_pipe_slot(1, false);
    const unsigned logits = scope_check_logits(band, winner);
    ok &= !bytes && !logits && pipe_tile_ok(&ticks, true) &&
          (!instrumented || scope_check_tiles(samples, &ticks, active));

    REPORT("Q8SCOPE,BAND,pass=%u,arm=%s,band=%u,run=%s,lo=%lu,hi=%lu,stack=0x%08lx,"
           "winner=%d,launches=%u,reads=%u,early=%u\n",
           pass, arm, band, kind, (unsigned long)ticks.start, (unsigned long)ticks.end,
           stack, winner, ticks.launches, ticks.reads, ticks.early);
    const pipe_transfer *pi = &incoming.transfer[0];
    REPORT("Q8SCOPE,PI,pass=%u,band=%u,run=%s,launch_lo=%lu,len_lo=%lu,launch_hi=%lu,"
           "join_lo=%lu,join_hi=%lu,status=0x%lx\n",
           pass, band, kind, (unsigned long)pi->launch_lo, (unsigned long)pi->len_lo,
           (unsigned long)pi->launch_hi, (unsigned long)pi->join_lo,
           (unsigned long)pi->join_hi, (unsigned long)pi->join_status);
    if (instrumented)
        for (unsigned i = 0; i < sizeof(scope_tiles) / sizeof(scope_tiles[0]); ++i) {
            const scope_tile *s = &samples[i];
            REPORT("Q8SCOPE,TILE,pass=%u,band=%u,tile=%u,pi_in=0x%lx,pi_out=0x%lx,"
                   "lo=%lu,in_hi=%lu,launch_hi=%lu,reduce_hi=%lu,wait_hi=%lu,out_hi=%lu,hi=%lu\n",
                   pass, band, scope_tiles[i], (unsigned long)s->pi_in, (unsigned long)s->pi_out,
                   (unsigned long)s->lo, (unsigned long)s->in_hi, (unsigned long)s->launch_hi,
                   (unsigned long)s->reduce_hi, (unsigned long)s->wait_hi,
                   (unsigned long)s->out_hi, (unsigned long)s->hi);
        }
    REPORT("Q8SCOPE,CHECK,pass=%u,band=%u,run=%s,bytes=%u,logit_bits=%u,ok=%d\n",
           pass, band, kind, bytes, logits, ok);
    return ok;
}

static void run_packet_scope(void)
{
    static const char *const arms[] = {"f0", "c0", "c1", "f1", "f1", "c1", "c0", "f0"};
    static pipe_plan plans[PIPE_BANDS];
    build_pipe_plan(true, plans);
    bool ok = true;
    for (unsigned i = 0; i < sizeof(scope_bands) / sizeof(scope_bands[0]); ++i) {
        unsigned band = scope_bands[i];
        const pipe_plan *next = &plans[band + 1];
        ok &= plans[band].count == 2 && next->count == 1 &&
              next->chunks[0].offset == 0 && next->chunks[0].bytes == PIPE_BYTES &&
              packet_retimed_tile[(band + 1) % sizeof(packet_retimed_tile)] == 0;
    }
    REPORT("Q8SCOPE,PLAN,order=f0/c0/c1/f1/f1/c1/c0/f0,bands=3/8,next=4/9,tiles=1/2/3/7/22/34\n");
#ifdef __mips__
    uint32_t kernel_lo = count_read();
    rsp_load(&rsp_wfmt_q8_full_packet);
    uint32_t kernel_hi = count_read(), act_lo = count_read();
    data_cache_hit_writeback(widened, sizeof(widened));
    rsp_load_data(widened, sizeof(widened), 0);
    uint32_t act_hi = count_read();
    REPORT("Q8SCOPE,SETUP,kernel_lo=%lu,kernel_hi=%lu,act_lo=%lu,act_hi=%lu,preload=%u\n",
           (unsigned long)kernel_lo, (unsigned long)kernel_hi, (unsigned long)act_lo,
           (unsigned long)act_hi, (unsigned)sizeof(widened));
#else
    memcpy(resident_widened, widened, sizeof(widened));
#endif
    unsigned runs = 0;
    for (unsigned pass = 0; ok && pass < sizeof(arms) / sizeof(arms[0]); ++pass)
        for (unsigned i = 0; ok && i < sizeof(scope_bands) / sizeof(scope_bands[0]); ++i)
            for (unsigned run = 0; ok && run < 2; ++run) {
                bool instrumented = (run == 1) != (pass >= 4);
                ok = scope_run(pass, arms[pass], scope_bands[i], plans, instrumented);
                runs += ok;
            }
#ifdef __mips__
    *SP_STATUS = SP_WSTATUS_SET_INTR_BREAK;
#endif
    mismatches += !ok;
    REPORT("Q8SCOPE,END,pass=%d,runs=%u,errors=%u\n", ok, runs, mismatches);
}
