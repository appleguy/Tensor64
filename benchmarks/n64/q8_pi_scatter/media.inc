static scatter_job scatter_jobs[PROJ_CROSS];
static uint8_t *scatter_page;
static uint8_t scatter_rank_by_slot[PROJ_CROSS];
static uint32_t scatter_prior_lba[PROJ_CROSS];

static bool scatter_prepare_media(bool prefill)
{
    FIL file;
    if (f_open(&file, "Tensor64 N1.z64", FA_READ) != FR_OK)
        return false;
    scatter_job reference[PROJ_CROSS];
    bool ok = scatter_order(projection_expected, false, reference);
    for (unsigned i = 0; ok && i < PROJ_CROSS; ++i) {
        unsigned slot = reference[i].word & 63, sector = scatter_sector(reference[i].rank);
        uint32_t cart = PROJ_REPLACE + slot * PROJ_PAGE;
        UINT got;
        ok = f_lseek(&file, sector * 512) == FR_OK &&
             f_read(&file, scatter_page, PROJ_PAGE, &got) == FR_OK && got == PROJ_PAGE;
        if (!ok)
            break;
        const uint8_t *want = scatter_page;
        if (prefill) {
            scatter_rank_by_slot[slot] = reference[i].rank;
            if (i < 57) {
                /* At least one of the two independent donors differs from
                 * this exact slice, even if some N1 slices repeat bytes. */
                unsigned donor = !memcmp(scatter_page, projection_oracle[0], PROJ_PAGE);
                sector = projection_file_sector[donor];
                want = projection_oracle[donor];
                if (!memcmp(scatter_page, want, PROJ_PAGE)) {
                    ok = false;
                    break;
                }
            }
            scatter_prior_lba[slot] = projection_lba + sector;
            ok = projection_fw_read(scatter_prior_lba[slot], cart);
        }
        ok = ok && projection_readback(cart, want, PROJ_PAGE, NULL);
    }
    return f_close(&file) == FR_OK && ok;
}
