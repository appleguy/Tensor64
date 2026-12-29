/* Accumulate only existing wait brackets, grouped by their paying operator.
 * An early request may be paid by a different operator from the submitter.
 * Keep the descriptor of the longest wait in each observed class. */
struct jsd_wait {
    uint64_t ticks;
    unsigned n, sectors, peak, seq, lba, length, over10ms;
};
static struct jsd_wait jsd[sizeof clocks/sizeof clocks[0]][sizeof clocks[0]/sizeof clocks[0][0]][3][3];

static void v8c_roll_charge(unsigned path, unsigned first, unsigned ticks,
                            unsigned seq, unsigned lba, unsigned sectors)
{
    struct jsd_wait *w=&jsd[phase_index][owner][path][first];
    if (!w->n || ticks>w->peak) {
        w->peak=ticks;
        w->seq=seq;
        w->lba=lba;
        w->length=sectors;
    }
    w->n++;
    w->sectors+=sectors;
    w->ticks+=ticks;
    w->over10ms+=ticks>=TICKS_FROM_MS(10);
}

/* Called after the final close. Never print while a transfer is live. */
static void jsd_report(unsigned end)
{
    for (unsigned i=0;i<end;i++)
    for (unsigned op=0;op<sizeof clocks[0]/sizeof clocks[0][0];op++)
    for (unsigned path=0;path<3;path++)
    for (unsigned first=0;first<3;first++) {
        const struct jsd_wait *w=&jsd[i][op][path][first];
        if (!w->n) continue;
        debugf(TAG ",SDWAIT,i=%u,op=%u,path=%u,first=%u,n=%u,sectors=%u,ticks=%llu,"
                   "peak=%u,seq=%u,lba=%u,len=%u,ge10ms=%u\n",
               i,op,path,first,w->n,w->sectors,(unsigned long long)w->ticks,w->peak,
               w->seq,w->lba,w->length,w->over10ms);
    }
}

/* tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1 */
