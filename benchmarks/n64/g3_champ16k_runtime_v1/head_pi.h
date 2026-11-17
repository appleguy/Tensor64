/* b-7bk.8.17 (--g3-head-b-pi): head B is not RDRAM-resident. The builder lays the
 * B region of z3_head.bin out as V/512 records [codes 32768 | scales 256], each
 * a complete 512-row sub-matrix in the RSP tile layout. Each record is DMA'd from the
 * cart image into a 2-slot RDRAM buffer while the RSP scans the previous one. The
 * chain is quiesced for the scan like g3_read_input (PI is owned by this thread). */
enum { G3_HB_ROWS = 512, G3_HB_CODES = G3_HB_ROWS * 64, G3_HB_SCALES = G3_HB_ROWS / 2,
       G3_HB_REC = G3_HB_CODES + G3_HB_SCALES, G3_HB_CHUNKS = E_VOCAB / G3_HB_ROWS };
static uint32_t g3_hb_xfers;
static uint8_t g3_hb_buf[2][G3_HB_REC] __attribute__((aligned(64)));

static bool g3_head_b_pi(void *ctx, const e_mat *b, const e_quant *q, int32_t *out) {
    if (!g3_head_b_rom || b->rows != E_VOCAB || b->cols != 128) return false;
    bool irq = policy_irq(stream.policy);
    unsigned was_stopped = chain.stopped;
    if (irq) { if (!chain_quiesce()) return false; }
    else if (stream.pending) fence_pending();
    bool ok = true;
    if (sd_pending && !sd_service(true)) ok = false;
    uint32_t reset_count = sc64aux_pi_reset_count();
    bool inflight = false;
    if (ok) {
        kernel_cache_wbi(g3_hb_buf, sizeof g3_hb_buf);
        dma_read_async(g3_hb_buf[0], g3_head_b_rom, G3_HB_REC);
        inflight = true;
    }
    for (unsigned c = 0; ok && c < G3_HB_CHUNKS; ++c) {
        uint8_t *cur = g3_hb_buf[c & 1];
        dma_wait(); inflight = false;
        g3_hb_xfers++; /* not stream.transfers: sustained accounting is loads*2 */
        if (sc64aux_pi_reset_count() != reset_count) { ok = false; break; }
        kernel_cache_inv(cur, G3_HB_REC);
        if (c + 1 < G3_HB_CHUNKS) {
            dma_read_async(g3_hb_buf[(c + 1) & 1], g3_head_b_rom + (c + 1) * G3_HB_REC, G3_HB_REC);
            inflight = true;
        }
        e_mat sub = {G3_HB_ROWS, 128, cur, cur + G3_HB_CODES, b->scale_exp};
        if (!rsp_gemv(ctx, &sub, q, out + c * G3_HB_ROWS)) ok = false;
    }
    if (inflight) dma_wait();
    if (irq) {
        disable_interrupts(); chain.stopped = was_stopped;
#if G3_INPUT_PRIORITY
        if (stream.policy == POL_SD_HOLD || stream.policy == POL_SD_SCHED) chain.sd_hold = 0;
#endif
        w7_chain_poll(&chain, &chain_hw); enable_interrupts();
    }
    return ok;
}
