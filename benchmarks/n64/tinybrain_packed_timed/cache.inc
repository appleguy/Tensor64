/* The first two DMAs acquire two dirty slots. From then on CPU loads only
 * the aligned final line of each 1680-byte tile (fold_strip). No CPU stores,
 * speculative parser, checksum, other alias, or change of owner is allowed.
 * The tail is last. Both full slots are invalidated before final readback. */
static bool selective;
static inline void maintain(uint8_t *data,unsigned i)
{
    if (!selective || i<2) {
        data_cache_hit_writeback_invalidate(data,bytes(i));
        return;
    }
    unsigned n=bytes(i)/TB_PK_Q6_TILE;
    for (unsigned j=0;j<n;++j)
        data_cache_hit_invalidate(data+j*TB_PK_Q6_TILE+1664,16);
    MEMORY_BARRIER();
}
