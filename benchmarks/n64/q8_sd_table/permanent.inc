static _Alignas(16) uint8_t permanent_guards[2][SECTOR_BYTES];

static bool permanent_check(const char *name, bool prefill, uint8_t *slab,
                            const uint8_t *want)
{
    const unsigned guards[2] = {PERMANENT_CART - SECTOR_BYTES, PERMANENT_CART + PI_PAGE};
    unsigned guard_bad[2] = {0}, bad = 0;
    span time;
    bool ok = true;
    if (prefill) {
        for (unsigned i = 0; ok && i < 2; ++i)
            ok = dma(UncachedAddr(permanent_guards[i]), ROM_PI + guards[i],
                     SECTOR_BYTES, true, false, &time);
    }
    for (unsigned off = 0; ok && off < PI_PAGE; off += LANDING_STRIPE) {
        if (prefill) {
            disable_interrupts();
            ok = prefill_fw_wait() &&
                 cart_write(FW_ARG0, early_lba(PERMANENT_SLOT) + off / SECTOR_BYTES) &&
                 cart_write(FW_ARG1, 0) && cart_write(FW_STATUS, 'I') && prefill_fw_wait() &&
                 cart_write(FW_ARG0, ROM_PI + PERMANENT_CART + off) &&
                 cart_write(FW_ARG1, LANDING_SECTORS) && cart_write(FW_STATUS, 's') &&
                 prefill_fw_wait();
            enable_interrupts();
        }
        if (!ok)
            break;
        set_guards(slab, LANDING_STRIPE);
        for (unsigned j = 0; j < LANDING_STRIPE; ++j)
            slab[j] = want[off + j] ^ 0xffu;
        ok = dma(slab, ROM_PI + PERMANENT_CART + off, LANDING_STRIPE, true, false, &time);
        if (ok) {
            for (unsigned j = 0; j < LANDING_STRIPE; ++j)
                bad += slab[j] != want[off + j];
            bad += guard_errors(slab, LANDING_STRIPE);
        }
    }
    for (unsigned i = 0; ok && i < 2; ++i) {
        ok = dma(slab, ROM_PI + guards[i], SECTOR_BYTES, true, false, &time);
        const uint8_t *saved = UncachedAddr(permanent_guards[i]);
        if (ok)
            for (unsigned j = 0; j < SECTOR_BYTES; ++j)
                guard_bad[i] += slab[j] != saved[j];
    }
    ok &= !bad && !guard_bad[0] && !guard_bad[1];
    debugf("SDOV,HANDOFF_PERMANENT,case=%s,phase=%s,owner=B0,cart=0x%08x,bytes=131072,"
           "bad=%u,guard_lo=%u,guard_hi=%u,ok=%d\n", name, prefill ? "pre" : "post",
           PERMANENT_CART, bad, guard_bad[0], guard_bad[1], ok);
    return ok;
}
