/* Each layer has exactly four candidates at its final live position.
 * Allocate two slots, three when the deployed down uses Q6. Rank within
 * the final four by observed fanout, breaking ties by smaller ID. */
static bool rx_plan(const struct v8x_plan *p)
{
    if (!rh.phase || rh.phase>4 || rx_layers>=12 || rx_layers!=p->layer ||
        p->count<4 || p->count>24 || !p->positions || rx_next!=rx_limit) return false;
    unsigned layer=p->layer, fan[24]={0}, last=0, used=0;
    for (unsigned j=0;j<p->count;j++) {
        const struct v8x_batch *b=p->batches+j;
        unsigned e=b->expert;
        if (e>=24 || fan[e] || !b->count || b->count>p->positions || !b->down_id) return false;
        rx_batch[j]=e;
        used|=1u<<e;
        fan[e]=b->count;
        for (unsigned t=0;t<b->count;t++)
            if (b->consumers[t].tile+1u==p->positions) last|=1u<<e;
    }
    if (__builtin_popcount(last)!=4) return false;
    rx_used[rh.phase][layer]=used;
    if (rh.phase==1) {
        unsigned quota=rx_map[layer].down==53 ? 3 : 2;
        for (unsigned j=0;j<quota;j++) {
            unsigned best=24;
            for (unsigned e=0;e<24;e++)
                if ((last&(1u<<e)) && (best==24 || fan[e]>fan[best])) best=e;
            if (best==24 || rx_alloc>=RX_SLOTS) return false;
            last&=~(1u<<best);
            rx_chosen[layer]|=1u<<best;
            rx_slot[layer][best]=++rx_alloc;
        }
    }
    rx_layer=layer;
    rx_layers++;
    rx_next=0;
    rx_limit=p->count*28;
    return true;
}

/* Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24 */
