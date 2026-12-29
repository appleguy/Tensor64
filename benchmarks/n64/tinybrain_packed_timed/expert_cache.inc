/* Exclusive DMA destinations. Both dirty slots are first acquired in full.
 * Thereafter only reduce() reads the aligned metadata. Invalidate the
 * incoming trailer footprint even when the previous shape was different.
 * Weight bytes go from PI to SP directly and are never CPU-loaded here.
 * A new owner or any intervening write must reacquire the entire slot. */
static bool selective;
static void maintain(uint8_t *data,unsigned i)
{
    if (!selective || i<2) {
        data_cache_hit_writeback_invalidate(data,bytes(i));
        return;
    }
    if (format_of(i)==TB_PK_Q6_HALF) {
        for (unsigned j=0;j<16;++j)
            data_cache_hit_invalidate(data+j*TB_PK_Q6_TILE+1664,16);
    } else {
        unsigned tiles=is_down(i)?16:24;
        for (unsigned j=0;j<tiles;++j)
            data_cache_hit_invalidate(data+j*TB_PK_Q4_TILE+1152,32);
    }
    MEMORY_BARRIER();
}
