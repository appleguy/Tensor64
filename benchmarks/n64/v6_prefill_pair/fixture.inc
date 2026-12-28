/* Keep the donor's canonical per-row outputs and build disjoint row storage. */
static void prepare_rows(shape p)
{
    fixture_row = 0;
    make_fixture(p);
    repack(p);
    prepare(p);
    reference(p);
    fixture_row = 1;
    make_fixture(p);
    prepare(p);
    reference(p);
}

static slot *result_slot(const launch_step *s)
{
    return &returned_rows[s->row][s->tile];
}

static const act4 *activation_ptr(unsigned id)
{
    return &act_rows[id/MAX_SLABS][id%MAX_SLABS];
}

static void reduce_step(shape p, const launch_step *s)
{
    reduce4(actual_rows[s->row] + s->tile%tile_rows(p)*LANES,
            result_slot(s), packed.q4[s->tile].halves+Q4_DMA/2,
            alpha_rows[s->row][s->tile/tile_rows(p)]);
}
