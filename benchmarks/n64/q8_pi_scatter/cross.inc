static bool projection_prime(unsigned pass)
{
    memset(&projection_receipt, 0, sizeof(projection_receipt));
    memset(&scatter_receipt, 0, sizeof(scatter_receipt));
    scatter_receipt.on = scatter_record[pass] == '1';
    if (!projection_boot())
        return false;
    for (unsigned i = 0; i < 3; ++i)
        if (!projection_readback(projection_sentinels[i], NULL, sizeof(projection_guards[i]),
                                 projection_guards[i]))
            return false;
    if (!scatter_prepare_media(true))
        return false;
    for (unsigned i = 0; i < PROJ_POST; ++i)
        if (!projection_fw_read(projection_lba + projection_file_sector[(i+1) % 8],
                                PROJ_LANDING + i * PROJ_PAGE))
            return false;
    if (!projection_check_media(true, false))
        return false;

    for (unsigned i = 0; i < PROJ_START; ++i)
        projection_ring[i] = (projection_desc){
            0xff5, PROJ_REPLACE + i * PROJ_PAGE, PROJ_PAGE, scatter_prior_lba[i]
        };
    uint32_t status;
    if (!profile_cart_read(MIX_SL_CTL, &status) || status & (MIX_LIST_ON | MIX_LIST_BUSY))
        return false;
    projection_armed = true;
    return mixed_write(MIX_SL_CTL, 0x5353) && profile_cart_read(MIX_SL_CTL, &status) &&
           status == MIX_LIST_ON && projection_publish(&projection_receipt.prime, 0, PROJ_START) &&
           projection_wait(&projection_receipt.prime);
}

static bool projection_before(unsigned pass, uint32_t tuple)
{
    projection_case *p = &projection_receipt;
    p->choose.lo = p->start = count_read();
    p->misses = projection_choose(&projection_state, projection_tops, projection_previous);
    p->choose.hi = count_read();
    if (p->misses != 57)
        return false;

    scatter_receipt.order.lo = count_read();
    bool ok = scatter_order(projection_state.jobs, scatter_policies[pass] == 's', scatter_jobs);
    for (unsigned i = 0; ok && i < PROJ_CROSS; ++i) {
        unsigned rank = scatter_jobs[i].rank, slot = scatter_jobs[i].word & 63;
        ok = scatter_rank_by_slot[slot] == rank;
        projection_ring[i] = (projection_desc){
            0xff5, PROJ_REPLACE + slot * PROJ_PAGE, PROJ_PAGE,
            projection_lba + scatter_sector(rank)
        };
    }
    scatter_receipt.order.hi = count_read();
    return ok && projection_boot() && scatter_arm() &&
           projection_publish(&p->cross, PROJ_START, PROJ_CROSS) && t64_pi_set(tuple) == tuple;
}
