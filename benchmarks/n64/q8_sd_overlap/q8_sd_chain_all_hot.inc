/* Keep cart guards live from before the first load through the last sweep. */
typedef enum { HOT_LOAD, HOT_BEFORE, HOT_AFTER } hot_phase;
static uint8_t hot_guards[DUO_BUNDLES][2][CHAIN_HOT_GUARD];
_Static_assert(PREFILL_SECTORS * SECTOR_BYTES == PI_LIMIT && PI_PAGE % PI_LIMIT == 0,
               "resident verification stripes must fit a cart page");

static bool chain_all_hot_guards(uint8_t *buffer, unsigned ordinal, bool snapshot, unsigned *bad)
{
    const unsigned cart = ROM_PI + chain_all_hot_cart(ordinal);
    const unsigned addresses[] = {cart - CHAIN_HOT_GUARD, cart + SD_BYTES};
    for (unsigned side = 0; side < 2; ++side) {
        span transfer;
        disable_interrupts();
        const bool ok = dma(buffer, addresses[side], CHAIN_HOT_GUARD, true, false, &transfer);
        enable_interrupts();
        if (!ok)
            return false;
        if (snapshot)
            memcpy(hot_guards[ordinal][side], buffer, CHAIN_HOT_GUARD);
        else
            for (unsigned i = 0; i < CHAIN_HOT_GUARD; ++i)
                *bad += buffer[i] != hot_guards[ordinal][side][i];
    }
    return true;
}

static bool chain_all_hot_check(const char *name, hot_phase phase)
{
    static const char *const labels[] = {"load", "before", "after"};
    if (list_active || fast_armed || timing_tuned)
        return false;
    uint8_t *scratch = malloc_uncached_aligned(16, PREFILL_SECTORS * SECTOR_BYTES + 32);
    if (!scratch)
        return false;
    uint8_t *buffer = scratch + 16;

    FIL file;
    const bool opened = f_open(&file, "Tensor64 N1.z64", FA_READ) == FR_OK;
    bool ok = opened;
    if (phase == HOT_LOAD)
        for (unsigned b = 0; ok && b < DUO_BUNDLES; ++b)
            ok = chain_all_hot_guards(buffer, b, true, NULL);

    for (unsigned b = 0; ok && b < DUO_BUNDLES; ++b) {
        const unsigned cart = chain_all_hot_cart(b);
        const uint32_t lba = bundles[b].lba;
        const uint8_t *oracle = bundles[b].oracle;
        unsigned bytes_bad = 0, guard_bad = 0, cart_guard_bad = 0;
        ok = chain_read(&file, b);
        for (unsigned sector = 0; ok && sector < EXTENT_SECTORS; sector += PREFILL_SECTORS) {
            unsigned n = EXTENT_SECTORS - sector;
            if (n > PREFILL_SECTORS)
                n = PREFILL_SECTORS;
            const unsigned offset = sector * SECTOR_BYTES, bytes = n * SECTOR_BYTES;
            const unsigned address = ROM_PI + cart + offset;
            duo_poison_destination(buffer, oracle + offset, bytes);
            disable_interrupts();
            if (phase == HOT_LOAD)
                ok = prefill_fw_wait() && cart_write(FW_ARG0, lba + sector) &&
                     cart_write(FW_ARG1, 0) && cart_write(FW_STATUS, 'I') && prefill_fw_wait() &&
                     cart_write(FW_ARG0, address) && cart_write(FW_ARG1, n) &&
                     cart_write(FW_STATUS, 's') && prefill_fw_wait();
            span transfer;
            ok = ok && dma(buffer, address, bytes, true, false, &transfer);
            enable_interrupts();
            if (ok)
                for (unsigned i = 0; i < bytes; ++i)
                    bytes_bad += buffer[i] != oracle[offset + i];
            guard_bad += guard_errors(buffer, bytes);
        }
        ok = ok && chain_all_hot_guards(buffer, b, false, &cart_guard_bad);
        ok = ok && !bytes_bad && !guard_bad && !cart_guard_bad;
        if (ok && phase == HOT_BEFORE && b == 0)
            for (unsigned slot = 0; slot < CHAIN_SLOTS; ++slot)
                duo_poison_destination(bundles[slot].ram, oracle + chain_band_begin(slot), CHAIN_SLOT_BYTES);
        debugf("SDOV,HOT_CHECK,case=%s,phase=%s,ordinal=%u,source=%c,lba=%lu,cart=0x%08x,"
               "sectors=%u,bytes_bad=%u,guard_bad=%u,cart_guard_bad=%u,ok=%d\n",
               name, labels[phase], b, 'a' + chain_source(b), (unsigned long)lba, cart,
               EXTENT_SECTORS, bytes_bad, guard_bad, cart_guard_bad, ok);
    }
    if (opened)
        ok = (f_close(&file) == FR_OK) && ok;
    if (!ok)
        debugf("SDOV,HOT_CHECK_ERROR,case=%s,phase=%s\n", name, labels[phase]);
    free_uncached(scratch);
    return ok;
}
