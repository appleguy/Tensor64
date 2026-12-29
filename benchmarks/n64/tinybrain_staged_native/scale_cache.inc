/* TBZI and TBZT. Only the pinned packed-path CPU reads are sparse.
 * Slot zero can also hold native copies, including a partial last line.
 * Zero state means unknown or dirty. The whole index path covers both. */
static const struct sc_shape {
    unsigned bytes,stride,offset,tiles,owners;
} sc_shapes[]={
SCALE_TABLE
};
static unsigned sc_previous[2];
static unsigned sc_uses[5][2][7];

#ifndef SC_LINE
/* Same Hit_Writeback_Invalidate_D operation as the linked SDK range loop. */
#define SC_LINE(p) __asm__ volatile("cache 0x15,0(%0)" :: "r"(p) : "memory")
#endif

static unsigned __attribute__((noinline)) dc_prepare(void *ram,unsigned bytes)
{
    unsigned slot=ram==hp_second ? 1 : ram==tbmd_packet() ? 0 : 2;
    if (slot==2) {
        /* Native bytes are copied into the primary buffer after scratch DMA.
         * Treat every scratch transaction as losing primary provenance. */
        sc_previous[0]=0;
        data_cache_hit_writeback_invalidate(ram,bytes);
        return slot;
    }
    unsigned mode=dc_mode;
    if (!MR_SP_JOINED || ((uintptr_t)ram&15) || (mode!=3 && mode!=4) || owner>=32)
        v8c_retain(&controller,233);
    unsigned next=1;
    for (;next<7;next++)
        if (bytes==sc_shapes[next].bytes && (sc_shapes[next].owners&(1u<<owner))) break;
    if (next==7) v8c_retain(&controller,233);
    unsigned prior=sc_previous[slot];
    /* No subsequent preparation is possible on an unjoined/failed ticket. */
    sc_previous[slot]=next;
    unsigned code=slot|(prior<<3);
    if (!prior || mode==3) {
        data_cache_writeback_invalidate_all();
        return code|4u;
    }
    const struct sc_shape *s=&sc_shapes[prior];
    for (unsigned tile=0;tile<s->tiles;tile++) {
        unsigned base=tile*s->stride;
        for (unsigned j=s->offset;j<s->stride;j+=16)
            SC_LINE((uint8_t *)ram+base+j);
    }
    return code;
}

static void sc_report(unsigned end)
{
    for (unsigned i=0;i<end;i++) for (unsigned s=0;s<2;s++) {
        const unsigned *p=sc_uses[i][s];
        debugf(TAG ",SCALE,i=%u,slot=%u,full=%u,q4=%u,d4=%u,d6=%u,v=%u,h=%u,t=%u\n",
               i,s,p[0],p[1],p[2],p[3],p[4],p[5],p[6]);
    }
}

/* Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1 */
