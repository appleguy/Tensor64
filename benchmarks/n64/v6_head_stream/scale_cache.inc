/* PI owns both clean 16-byte-aligned parity spans. CPU loads only Q6 scales. */
_Static_assert(TILE == Q6_DMA+16 && !(TILE&15) && !(Q6_DMA&15), "packed scale line");
static bool scale_mode;
static unsigned claim_start, claim_end, alias_tiles, alias_changed, alias_bad;
static uint16_t old_scale[MAX_TILES];

static void claim_cache(void)
{
    claim_start = count();
    for (unsigned p = 0; p < 2; ++p)
        data_cache_hit_writeback_invalidate(cached(TARGET+p*STRIDE-GUARD),CAPACITY+2*GUARD);
    MEMORY_BARRIER();
    claim_end = count();
}

static inline void cache_before_pi(unsigned dst, unsigned bytes, band_time *time)
{
    if ((dst|bytes)&15u || bytes%TILE)
        fail("scale_alignment");
    unsigned start = count();
    if (scale_mode) {
        const uint8_t *base = cached(dst);
        for (unsigned i = Q6_DMA; i < bytes; i += TILE)
            __asm__ volatile ("cache 0x11,0(%0)" :: "r"(base+i) : "memory");
    } else {
        data_cache_hit_invalidate(cached(dst),bytes);
    }
    unsigned end = count();
    time->cache_count += end-start;
    time->cache_lines += scale_mode ? bytes/TILE : bytes/16;
}

/* Prime a real cached alias with the old packet immediately before PI ownership. */
static void prime_scale_aliases(unsigned dst, unsigned tiles)
{
    const volatile tile6 *packet = cached(dst);
    for (unsigned i = 0; i < tiles; ++i)
        old_scale[i] = packet[i].halves[Q6_DMA/2];
}

static void check_scale_aliases(unsigned dst, unsigned tiles)
{
    const volatile tile6 *packet = cached(dst);
    alias_tiles += tiles;
    for (unsigned i = 0; i < tiles; ++i) {
        alias_changed += old_scale[i] != packed.q6[i].halves[Q6_DMA/2];
        for (unsigned l = 0; l < LANES; ++l)
            alias_bad += packet[i].halves[Q6_DMA/2+l] != packed.q6[i].halves[Q6_DMA/2+l];
    }
}
