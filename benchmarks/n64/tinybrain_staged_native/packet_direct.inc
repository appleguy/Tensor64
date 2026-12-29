/* Only the packed callback may DMA into this exact prefix of buffer.
 * The native reader, including native down, always uses scratch. */
extern void *tbmd_packet(void);
static unsigned ready_count,landed_mark[4];
static bool wrong_landing;
static void packet_ready(void *ctx,void *dst,size_t n)
{
    if (ctx!=&controller || dst!=tbmd_packet() || n!=PACKET) wrong_landing=true;
    ++ready_count;
    (void)get_ticks();
}
static int bind_packets(void)
{
    const struct v8_staged_grant grant={
        .base=tbmd_packet(), .bytes=PACKET, .direct_ready=packet_ready
    };
    return v8_staged_bind_pair_direct(&file,&packed,&grant);
}
static int read_packet(uint32_t offset,void *dst,size_t n)
{
    unsigned before=ready_count,prior_copies=copies;
    if (n!=PACKET || (offset&511) || dst!=tbmd_packet()) return -1;
    if ((*SP_STATUS&(SP_STATUS_HALTED|SP_STATUS_DMA_FULL|SP_STATUS_DMA_BUSY))!=SP_STATUS_HALTED)
        v8c_retain(&controller,116);
    if (v8_staged_read_packed_at(offset,dst,n) || wrong_landing) return -1;
    if (ready_count==before) {
        if (copies!=prior_copies+1) return -1;
        uint32_t t=v8c_clock();
        data_cache_hit_writeback(dst,n);
        MEMORY_BARRIER();
        current.wb+=v8c_clock()-t;
    } else if (ready_count!=before+1 || copies!=prior_copies) {
        return -1;
    }
    ++current.reads;
    return 0;
}
/* Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24 */
