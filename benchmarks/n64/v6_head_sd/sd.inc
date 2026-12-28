/* Resolve only the two accepted data extents. f_lseek may read FAT metadata.
 * A stale or relocated file never authorizes a raw sequencer request. */
static const char *mixed_read_oracles(void)
{
    FIL f;
    if (f_open(&f, "Tensor64 N1.z64", FA_READ) != FR_OK)
        return "file_open";
    const FATFS *fs = f.obj.fs;
    const char *reason = "extent";
    const unsigned csize = fs->csize;
#if FF_MAX_SS != FF_MIN_SS
    if (fs->ssize != MIX_SECTOR)
        goto done;
#else
    _Static_assert(FF_MAX_SS == MIX_SECTOR, "512-byte card sectors");
#endif
    if (!csize || f_size(&f) < (mixed_offsets[1]+MIX_SECTORS)*MIX_SECTOR)
        goto done;
    for (unsigned w = 0; w < MIX_WINDOWS; ++w) {
        unsigned off = 0;
        uint8_t *dst = mixed_oracle[w];
        while (off < MIX_SECTORS) {
            const unsigned sec = mixed_offsets[w]+off;
            const unsigned in = sec%csize;
            unsigned sectors = csize-in;
            if (sectors > MIX_SECTORS-off)
                sectors = MIX_SECTORS-off;
            UINT got;
            const unsigned bytes = sectors*MIX_SECTOR;
            if (f_lseek(&f, sec*MIX_SECTOR) != FR_OK ||
                f_read(&f, dst, bytes, &got) != FR_OK || got != bytes ||
                f.clust < 2 || f.clust >= fs->n_fatent ||
                (uint64_t)fs->database + (uint64_t)(f.clust-2)*csize + in !=
                    (uint64_t)accepted_lba[w]+off)
                goto done;
            off += sectors;
            dst += bytes;
        }
        mixed_lba[w] = accepted_lba[w];
    }
    reason = NULL;
done:
    return f_close(&f) == FR_OK ? reason : "file_close";
}

static unsigned poison_stripe(uint8_t *const oracle[MIX_WINDOWS])
{
    for (unsigned from = 1; from+MIX_SLAB <= MIX_SECTORS; ++from) {
        bool distinct = true;
        for (unsigned i = 0; i < MIX_JOBS && distinct; ++i)
            for (unsigned s = 0; s < SD_SECTORS && distinct; ++s)
                distinct = memcmp(oracle[0]+(from+s)*MIX_SECTOR,
                                  oracle[0]+(i*SD_PAGE_SECTORS+s)*MIX_SECTOR,
                                  MIX_SECTOR) != 0;
        if (distinct)
            return from;
    }
    return 0;
}
