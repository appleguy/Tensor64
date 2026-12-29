/* Checked ranked placement. The transport adapter supplies the current packet
 * offset and padded byte count from its independently checked model. */
static inline bool mrp_slice(unsigned layer,unsigned *first,unsigned *count)
{
    if (layer>=MRP_LAYERS) return false;
#ifdef MRP_PARTIAL
    if (!mrp_covered[layer]) return false;
#endif
    *first=mr_start[layer];
    *count=mr_start[layer+1]-*first;
    return true;
}

static inline bool mrp_guard_span(unsigned slot,unsigned *start,unsigned *end)
{
    if (slot>=(unsigned)MR_COUNT) return false;
    *start=mr_base[slot]-mrp_guards[slot][0];
    *end=mr_base[slot]+mr_size[slot]+mrp_guards[slot][1];
    return true;
}

static inline bool mrp_source(unsigned slot,unsigned offset,unsigned padded,unsigned *out)
{
    if (slot>=(unsigned)MR_COUNT || !padded || offset>mr_size[slot] ||
        padded>mr_size[slot]-offset) return false;
    *out=mr_base[slot]+offset;
    return true;
}
