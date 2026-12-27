/* K144. Only the first A can start with a resident PI page. All sector
 * offsets and ACKs remain relative to the beginning of the logical expert. */
enum {
    PREFIX_CART = 0x02200000,
    PREFIX_SECTORS = PI_PAGE / SECTOR_BYTES,
    K144_JOBS = sizeof(compact_prefix) / sizeof(compact_prefix[0]) - 1,
};
_Static_assert(PREFIX_CART >= CART_SCRATCH + SD_BYTES && PREFIX_CART % PI_PAGE == 0 &&
               PREFIX_CART + PI_PAGE <= 0x03800000, "dedicated aligned cart page");
_Static_assert(K144_JOBS == 10 && PREFIX_SECTORS == 256, "one fewer K144 job");

/* Set once before prefill. The last base is the terminal global HEAD. */
static bool pinned;

static unsigned job_base(unsigned ordinal)
{
    return ordinal * K144_JOBS - (pinned && ordinal != 0);
}

static unsigned sd_sector(unsigned ordinal, unsigned local_job)
{
    return compact_prefix[local_job] + (pinned && ordinal == 0 ? PREFIX_SECTORS : 0);
}

static unsigned pi_source(unsigned ordinal, unsigned offset)
{
    return (pinned && ordinal == 0 && offset < PI_PAGE ? PREFIX_CART : CART_SCRATCH) + offset;
}

static unsigned band_fence(unsigned ordinal, unsigned end)
{
    /* Gate the entire band, including a possible page split, for both
     * synchronous PI and the previous band's speculative launch. */
    if (pinned && ordinal == 0) {
        if (end <= PI_PAGE)
            return 0;
        end -= PI_PAGE;
    }
    return job_base(ordinal) + extent_job_fence(&extent_plans[COMPACT_PLAN], end);
}

static unsigned next_expert(unsigned sent)
{
    /* Called only after posting all of A. */
    return (sent + pinned) / K144_JOBS;
}

static unsigned release_jobs(unsigned expert, unsigned observed, unsigned ack, unsigned sent)
{
    unsigned next = next_expert(sent);
    if (next >= DUO_BUNDLES)
        return 0;
    unsigned posted = sent - job_base(next);
    if (posted == SLICE_PREFIX_JOBS)
        return ack == EXTENT_SECTORS ? K144_JOBS - SLICE_PREFIX_JOBS : 0;
    /* The resident page never counts as an observed SD completion. */
    if (!posted && next == expert + 1 && observed >= job_base(expert) + 8 &&
        ack >= compact_prefix[SLICE_PREFIX_JOBS])
        return SLICE_PREFIX_JOBS;
    return 0;
}
