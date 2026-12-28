typedef struct {
    unsigned jobs, polls, sd_bad, sd_guard;
    mix_span stage, post, first, head;
    uint32_t first_raw, head_raw;
} list_time;

static _Alignas(16) uint8_t outside[2][MIX_SECTOR];

static bool compare_window(bool prefill, list_time *t)
{
    const uint32_t base = 0x10000000u+mixed_cart[0];
    uint8_t *ram = CachedAddr(mixed_slab);
    for (unsigned side = 0; side < 2; ++side) {
        const uint32_t cart = side ? base+MIX_BYTES : base-MIX_SECTOR;
        data_cache_hit_invalidate(ram, MIX_SECTOR);
        if (!mixed_dma(mixed_slab, cart, MIX_SECTOR, true))
            return false;
        data_cache_hit_invalidate(ram, MIX_SECTOR);
        if (prefill)
            memcpy(outside[side], ram, MIX_SECTOR);
        else
            t->sd_guard += memcmp(outside[side], ram, MIX_SECTOR) != 0;
    }
    for (unsigned off = 0; off < MIX_BYTES; off += STRIPE) {
        if (prefill && !fill_stripe(base+off))
            return false;
        const unsigned useful = !prefill && t->jobs && off%PAGE_BYTES == 0 ? SD_BYTES : 0;
        const uint8_t *poison = mixed_oracle[0]+mixed_poison*MIX_SECTOR;
        const uint8_t *source = mixed_oracle[0]+off;
        memset(ram - MIX_GUARD, 0x5a, MIX_GUARD);
        memset(ram + STRIPE, 0xa5, MIX_GUARD);
        for (unsigned i = 0; i < STRIPE; ++i)
            ram[i] = (i < useful ? source[i] : poison[i]) ^ 0xff;
        data_cache_hit_writeback_invalidate(ram - MIX_GUARD, STRIPE+2*MIX_GUARD);
        if (!mixed_dma(mixed_slab, base+off, STRIPE, true))
            return false;
        data_cache_hit_invalidate(ram - MIX_GUARD, STRIPE+2*MIX_GUARD);
        for (unsigned i = 0; i < STRIPE; ++i)
            t->sd_bad += ram[i] != (i < useful ? source[i] : poison[i]);
        for (int i = 0; i < MIX_GUARD; ++i)
            t->sd_guard += ram[i-MIX_GUARD] != 0x5a || ram[STRIPE+i] != 0xa5;
    }
    return !(t->sd_bad | t->sd_guard);
}

static __attribute__((noinline,noclone)) bool stage_list(list_time *t)
{
    uint32_t raw;
    if (!compare_window(true,t) || !batch_words(mixed_ring,mixed_lba[0]))
        return false;
    data_cache_hit_writeback(mixed_ring,sizeof mixed_ring);
    t->stage.lo = count();
    mixed_list = true; /* Recovery owns the controller from the enable write. */
    const bool ok = mixed_write(MIX_SL_CTL,0x5353) &&
        profile_cart_read(MIX_SL_CTL,&raw) && raw == MIX_LIST_ON &&
        mixed_dma(mixed_ring,MIX_SL_RING,sizeof mixed_ring,false);
    t->stage.hi = count();
    return ok;
}

static __attribute__((noinline,noclone)) bool post_list(list_time *t)
{
    if (!profile_supported)
        return true;
    if (!profile_pi_idle() || t64_pi_set(profile_boot) != profile_boot)
        return false;
    t->post.lo = count();
    const bool ok = mixed_write(MIX_SL_TAIL,t->jobs);
    t->post.hi = count();
    return ok && t64_pi_set(PIPE_C_TUNED) == PIPE_C_TUNED;
}

static __attribute__((noinline,noclone)) bool drain_list(list_time *t)
{
    unsigned observed = 0;
    if (!profile_pi_idle() || t64_pi_set(profile_boot) != profile_boot)
        return false;
    for (unsigned i = 0; ; ++i) {
        mix_span bracket;
        uint32_t raw = 0;
        bracket.lo = count();
        const bool ok = profile_cart_read(MIX_SL_CTL,&raw);
        bracket.hi = count();
        const unsigned head = (raw >> 16) & 63u;
        if (!ok || !(raw & MIX_LIST_ON) || raw & MIX_LIST_ERROR ||
            (raw & 63u) != t->jobs || head < observed || head > t->jobs)
            return false;
        if (!i) {
            t->first = bracket;
            t->first_raw = raw;
        }
        t->polls = i+1;
        observed = head;
        if (head == t->jobs) {
            if (raw & MIX_LIST_BUSY)
                return false;
            t->head = bracket;
            t->head_raw = raw;
            return true;
        }
        if (bracket.hi-t->post.hi >= TICKS_FROM_MS(1000))
            return false;
        wait_ticks(TICKS_FROM_US(50));
    }
}

static void emit_sd(unsigned id, const list_time *t, bool ok)
{
    debugf("V6HD,SD,id=%u,jobs=%u,stage_lo=%lu,stage_hi=%lu,post_lo=%lu,post_hi=%lu,first_lo=%lu,first_hi=%lu,first=0x%08lx,head_lo=%lu,head_hi=%lu,head=0x%08lx,polls=%u,sd_bad=%u,sd_guard=%u,ok=%u\n",
           id,t->jobs,t->stage.lo,t->stage.hi,t->post.lo,t->post.hi,t->first.lo,t->first.hi,
           t->first_raw,t->head.lo,t->head.hi,t->head_raw,t->polls,t->sd_bad,t->sd_guard,ok);
}
