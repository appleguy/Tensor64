/* The .22.6 approved read-only windows. Cart offsets exclude the PI bus base. */
enum {
    MIX_SECTOR = 512, MIX_SECTORS = 2048, MIX_BYTES = MIX_SECTOR * MIX_SECTORS,
    MIX_SLAB = 128, MIX_GUARD = 16, MIX_WINDOWS = 2, MIX_JOBS = 8,
    MIX_SL_CTL = 0x1fff0050, MIX_SL_TAIL = 0x1fff0054, MIX_SL_RING = 0x1fff0800,
    SD_PAGE_SECTORS = 256, SD_SECTORS = 111, SD_BYTES = SD_SECTORS * MIX_SECTOR,
    PAGE_BYTES = SD_PAGE_SECTORS * MIX_SECTOR, STRIPE = MIX_SLAB * MIX_SECTOR,
};
static const unsigned mixed_offsets[MIX_WINDOWS] = {4896, 7344};
static const uint32_t accepted_lba[MIX_WINDOWS] = {6888736, 6891184};
static const uint32_t mixed_cart[MIX_WINDOWS] = {0x02000000, 0x02140000};
static const char physical_arms[] = "csscsccs";
_Static_assert(MIX_JOBS * PAGE_BYTES == MIX_BYTES && SD_BYTES < STRIPE,
               "111 sectors fit in each original page");
_Static_assert(MIX_JOBS < 63 && (0x02000000 % PAGE_BYTES) == 0,
               "bounded one-shot list and aligned destinations");

static bool batch_words(uint32_t *words, uint32_t lba)
{
    if (lba != accepted_lba[0])
        return false;
    for (unsigned i = 0; i < MIX_JOBS; ++i) {
        *words++ = ((SD_SECTORS - 1) << 4) | 5u;
        *words++ = mixed_cart[0] + i * PAGE_BYTES;
        *words++ = SD_BYTES;
        *words++ = lba + i * SD_PAGE_SECTORS;
    }
    return true;
}
