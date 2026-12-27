enum {
    EARLY_JOBS = 8, EARLY_CART = 0x03700000, EARLY_END = 0x03800000,
    EARLY_SECTORS = PI_PAGE / SECTOR_BYTES, EARLY_LAST = 17136 + EARLY_SECTORS,
    HOT_SECTORS = 2 * EARLY_SECTORS, K144_JOBS = 10,
};
_Static_assert(EARLY_CART + EARLY_JOBS * PI_PAGE == EARLY_END &&
               CART_SCRATCH + SD_BYTES < EARLY_CART &&
               EARLY_JOBS + DUO_BUNDLES * K144_JOBS < RING_SLOTS,
               "landing extent and ring do not wrap");
static const unsigned early_offsets[EARLY_JOBS] = {4896,7344,5152,7600,10048,12240,12496,17136};
enum handoff_mode { COLD, DISCARD, HIT };
static const enum handoff_mode handoff_modes[] = {COLD, DISCARD, HIT, HIT, DISCARD, COLD};

static enum handoff_mode handoff_mode;
static bool hot_ready;

static unsigned early_jobs(void)
{
    return handoff_mode == COLD ? 0 : EARLY_JOBS;
}

static unsigned job_base(unsigned ordinal)
{
    unsigned shortened = ordinal < 2 ? ordinal : 2;
    return early_jobs() + ordinal * K144_JOBS - (handoff_mode == HIT ? 2 * shortened : 0);
}

static unsigned hot_sectors(unsigned ordinal)
{
    return handoff_mode == HIT && ordinal < 2 ? HOT_SECTORS : 0;
}

static unsigned sd_sector(unsigned ordinal, unsigned local_job)
{
    return compact_prefix[local_job] + hot_sectors(ordinal);
}

static unsigned pi_source(unsigned ordinal, unsigned offset)
{
    if (hot_ready && offset < hot_sectors(ordinal) * SECTOR_BYTES) {
        unsigned slot = 2 * (offset / PI_PAGE) + ordinal;
        return EARLY_CART + slot * PI_PAGE + offset % PI_PAGE;
    }
    return CART_SCRATCH + offset;
}

static unsigned band_fence(unsigned ordinal, unsigned end)
{
    const unsigned hot = hot_sectors(ordinal) * SECTOR_BYTES;
    /* The joined early slots and SD suffix both have to cover the whole band. */
    if (hot && end <= hot)
        return EARLY_JOBS;
    return job_base(ordinal) + extent_job_fence(&extent_plans[COMPACT_PLAN], end - hot);
}

static unsigned next_expert(unsigned sent)
{
    unsigned next = 0;
    while (next < DUO_BUNDLES && sent >= job_base(next + 1))
        ++next;
    return next;
}

static unsigned release_jobs(unsigned expert, unsigned observed, unsigned ack, unsigned sent)
{
    const unsigned next = next_expert(sent);
    if (next >= DUO_BUNDLES)
        return 0;
    const unsigned total = job_base(next + 1) - job_base(next);
    const unsigned prefix = total - 4;
    const unsigned posted = sent - job_base(next);
    if (posted == prefix)
        return ack == EXTENT_SECTORS ? 4 : 0;
    if (!posted && next == expert + 1 && observed >= job_base(expert) + 8 && ack >= 1424)
        return prefix;
    return 0;
}
