/* At the end of each three-tile tranche the SP is halted and all SP
 * transfers have joined. The CPU still owns this band (including the
 * pending reductions). Advance PI only if it could start another piece. */
static inline void opportunity(run_state *r, output_pipe *pipe,
                               unsigned band, unsigned slice)
{
    if (!pipe->busy || pipe->piece>=sizeof cuts/sizeof cuts[0])
        return;
    const unsigned next=cuts[pipe->piece].band;
    if (next>=O0+band+4)
        return;
    const signed char owner=r->owner[(next-O0)%4];
    if (owner>=0 && (unsigned)owner!=next)
        fail("o_slot");
    const unsigned before=pipe->piece;
    const unsigned start=r->diagnostic ? count() : 0;
    output_progress(r,pipe,false);
    if (r->diagnostic) {
        const unsigned cost=count()-start;
        const bool advanced=pipe->piece!=before;
        const unsigned bit=1u<<slice;
        probe_log *d=&r->probes[band];
        d->checked|=bit;
        if (advanced) {
            d->hit|=bit;
            d->paid_hit+=cost;
        } else {
            d->paid_busy+=cost;
        }
    }
}
