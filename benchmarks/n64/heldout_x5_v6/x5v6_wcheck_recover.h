/* Per-pack weight check, part 2 (X5V6_WCHECK builds only; included by x5v6_main.c after the chain and PI-fast helpers).
 * CPU Fletcher-64 over scales + CPU tail, slow-timing re-read of a pack, directory load, test fault injection, case log. */
#if !X5V6_PI_FAST
#error "X5V6_WCHECK needs X5V6_PI_FAST (the re-read switches DOM1 back to the slow timing)"
#endif
#ifndef X5V6_WCHECK_INJECT
#define X5V6_WCHECK_INJECT 0   /* 0 none, 1 code, 2 scale, 3 norm, 4 embed, 5 late (code between loop 0 and 1), 6 persist */
#endif
#ifndef X5V6_WCHECK_INJ_STEP
#define X5V6_WCHECK_INJ_STEP 125u   /* model_pass_index (token position) of the fault; 124 prefill steps precede the 4 timed tokens */
#endif
#ifndef X5V6_WCHECK_INJ_LAYER
#define X5V6_WCHECK_INJ_LAYER 3u    /* global layer = pack within the token, 0..2G-1 */
#endif
#ifndef X5V6_WCHECK_INJ_MAT
#define X5V6_WCHECK_INJ_MAT 3u      /* 0 Wq, 1 Wk, 2 Wv, 3 Wo, 4 Wg, 5 Wu, 6 Wd */
#endif
#ifndef X5V6_WCHECK_INJ_WORD
#define X5V6_WCHECK_INJ_WORD 5u     /* 32-bit word index inside the chosen region */
#endif
enum { WC_INJ_NONE, WC_INJ_CODE, WC_INJ_SCALE, WC_INJ_NORM, WC_INJ_EMBED, WC_INJ_LATE, WC_INJ_PERSIST };

static size_t wc_code_off[E_NMAT], wc_scale_off[E_NMAT], wc_scale_len[E_NMAT];
static bool wc_inj_done, wc_inj_late_seen, wc_inj_persist_done;
static void wc_case_reset(void) {
    size_t o = 0;
    for (unsigned k = 0; k < E_NMAT; ++k) {
        wc_code_off[k] = o;
        o = align64(o + (size_t)MAT_ROWS[k] * MAT_COLS[k] / 2);
        wc_scale_off[k] = o; wc_scale_len[k] = (MAT_ROWS[k] / 8) * ((MAT_COLS[k] + 63) / 64) * 2;
        o = align64(o + wc_scale_len[k]);
    }
    memset(&wc_cnt, 0, sizeof wc_cnt);
    wc_ev_n = 0;
    wc_inj_done = wc_inj_late_seen = wc_inj_persist_done = false;
}
static bool wc_load_dir(unsigned g) {
    uint8_t hdr[64] __attribute__((aligned(16)));
    const core_image *im = &stream.images[g];
    kernel_cache_wbi(hdr, sizeof(hdr));
    dma_read(hdr, im->rom_addr, sizeof(hdr));
    kernel_cache_inv(hdr, sizeof(hdr));
    uint32_t off = rd32be(hdr + 32), cnt = rd32be(hdr + 36);
    if (memcmp(hdr + 40, "T64WCK01", 8) || cnt != LAYERS_PER_GROUP || (off & 63u) || off + WC_DIR_BYTES > im->file_bytes) {
        X5_STEP_FAIL("wcheck_dir_header", "group=%u,off=%u,count=%u,file_bytes=%u", g, (unsigned)off, (unsigned)cnt, (unsigned)im->file_bytes);
        return false;
    }
    kernel_cache_wbi(wc_dir[g], WC_DIR_BYTES);
    dma_read(wc_dir[g], im->rom_addr + off, WC_DIR_BYTES);
    kernel_cache_inv(wc_dir[g], WC_DIR_BYTES);
    return true;
}
static inline void wc_fl64_acc(const uint8_t *p, size_t n, uint64_t *s1, uint64_t *s2) {
    uint64_t a = *s1, b = *s2;
    const uint64_t *w = (const uint64_t *)p;
    for (size_t i = 0; i < n / 8; ++i) { a += w[i]; b += a; }
    *s1 = a; *s2 = b;
}
/* Fletcher-64 over the seven scale ranges and the CPU tail of the pack at p; the scale lines are invalidated first (the
 * CPU never read them before this check, and a previous pack of the same slot may have left lines behind). */
static bool wc_pack_sum_ok(uint8_t *p, unsigned group, unsigned layer) {
    uint64_t s1 = 0, s2 = 0;
    for (unsigned k = 0; k < E_NMAT; ++k) {
        data_cache_hit_invalidate(p + wc_scale_off[k], wc_scale_len[k]);
        wc_fl64_acc(p + wc_scale_off[k], wc_scale_len[k], &s1, &s2);
    }
    wc_fl64_acc(p + stream.cpu_off, stream.images[group].layer_bytes[layer] - stream.cpu_off, &s1, &s2);
    const uint64_t *d = (const uint64_t *)(wc_dir[group] + layer * WC_ENTRY_BYTES + E_NMAT * WC_SIG_BYTES);
    return d[0] == s1 && d[1] == s2;
}
static void wc_flip(uint8_t *p) { volatile uint32_t *u = (volatile uint32_t *)UncachedAddr(p); *u ^= 0x00000100u; }
static uint8_t *wc_inj_target(uint8_t *slot) {
    switch (X5V6_WCHECK_INJECT) {
    case WC_INJ_SCALE: return slot + wc_scale_off[X5V6_WCHECK_INJ_MAT] + 4u * X5V6_WCHECK_INJ_WORD;
    case WC_INJ_NORM: return slot + stream.cpu_off + 4u * X5V6_WCHECK_INJ_WORD;
    case WC_INJ_EMBED: return slot + stream.cpu_off + 2u * E_D * 4u + 4u * X5V6_WCHECK_INJ_WORD;
    default: return slot + wc_code_off[X5V6_WCHECK_INJ_MAT] + 4u * X5V6_WCHECK_INJ_WORD;
    }
}
/* One fault per case, written through the uncached alias right after the pack is finalized (modes 1-4, 6). */
static void wc_inject_pack(uint64_t k, unsigned global_layer) {
    if (X5V6_WCHECK_INJECT == WC_INJ_NONE || X5V6_WCHECK_INJECT == WC_INJ_LATE || wc_inj_done) return;
    if (stream.model_pass_index != X5V6_WCHECK_INJ_STEP || global_layer != X5V6_WCHECK_INJ_LAYER) return;
    wc_flip(wc_inj_target(slot_ptr(k)));
    wc_inj_done = true; wc_cnt.inject++;
}
/* Mode 5: flip a code word of the target matrix between its loop-0 and loop-1 uses. */
static void wc_inject_gemv(int idx) {
    if (X5V6_WCHECK_INJECT != WC_INJ_LATE || idx < 0 || wc_inj_done) return;
    if (stream.model_pass_index != X5V6_WCHECK_INJ_STEP || (unsigned)idx != X5V6_WCHECK_INJ_LAYER * E_NMAT + X5V6_WCHECK_INJ_MAT) return;
    if (!wc_inj_late_seen) { wc_inj_late_seen = true; return; }
    unsigned g = X5V6_WCHECK_INJ_LAYER / LAYERS_PER_GROUP, l = X5V6_WCHECK_INJ_LAYER % LAYERS_PER_GROUP;
    wc_flip(wc_inj_target(slot_ptr(ring_load_id(stream.model_pass_index, g, l))));
    wc_inj_done = true; wc_cnt.inject++;
}
/* Mode 6: the fault comes back in the freshly re-read data. */
static void wc_inject_persist(uint64_t k) {
    if (X5V6_WCHECK_INJECT != WC_INJ_PERSIST || !wc_inj_done || wc_inj_persist_done) return;
    wc_flip(wc_inj_target(slot_ptr(k)));
    wc_inj_persist_done = true; wc_cnt.inject++;
}
/* Re-read the pack k from the cartridge at the slow timing (5,5,15,1) into its slot, then restore the fast timing. */
static bool wc_reread(uint64_t k) {
    wc_cnt.rereads++;
    if (!p5_active) return false;
    bool fast = x5_dom1_pwd == 4u;
    if (!chain_quiesce()) { chain_resume(); return false; }
    if (fast) { wc_cnt.fast_sets++; if (!x5_pi_fast_set(false)) { chain_resume(); return false; } }
    const core_image *im = &stream.images[load_group(k)];
    unsigned l = load_layer(k);
    uint32_t bytes = im->layer_bytes[l];
    uint8_t *dst = slot_ptr(k);
    dma_read_async(dst, im->rom_addr + im->layer_off[l], bytes);
    dma_wait();
    data_cache_hit_invalidate(dst, bytes);
    wc_inject_persist(k);
    bool ok = true;
    if (fast) { wc_cnt.fast_sets++; ok = x5_pi_fast_set(true); }
    chain_resume();
    return ok;
}
/* Command check failed: re-read the pack holding matrix idx and re-verify its CPU-side sums. The caller re-submits. */
static bool wc_recover_idx(int idx) {
    unsigned layer = (unsigned)idx / E_NMAT, g = layer / LAYERS_PER_GROUP, l = layer % LAYERS_PER_GROUP;
    uint64_t k = ring_load_id(stream.model_pass_index, g, l);
    return wc_reread(k) && wc_pack_sum_ok(slot_ptr(k), g, l);
}
/* Pack check, once per pack right after finalize and before map_stream_layer. */
static bool wc_check_pack(uint64_t k, unsigned group, unsigned layer) {
    uint8_t *p = slot_ptr(k);
    wc_cnt.packs++;
    wc_inject_pack(k, group * LAYERS_PER_GROUP + layer);
    if (wc_pack_sum_ok(p, group, layer)) return true;
    wc_cnt.cpu_mismatch++;
    if (!wc_reread(k) || !wc_pack_sum_ok(p, group, layer)) {
        wc_cnt.fail++;
        X5_STEP_FAIL("wcheck_unrecoverable_pack", "group=%u,layer=%u,k=%u,pass=%u", group, layer, (unsigned)k, stream.model_pass_index);
        return false;
    }
    wc_cnt.recovered++;
    return true;
}
static void wc_log_case(const char *name, unsigned rep) {
    for (unsigned i = 0; i < wc_ev_n; ++i) {
        char g[2 * WC_SIG_BYTES + 1], w[2 * WC_SIG_BYTES + 1];
        for (unsigned j = 0; j < WC_SIG_BYTES; ++j) {
            snprintf(g + 2 * j, 3, "%02x", wc_ev[i].got[j]); snprintf(w + 2 * j, 3, "%02x", wc_ev[i].want[j]);
        }
        w7_log("T64BENCH,X5_WCHECK_SIG,case=%s,rep=%u,n=%u,idx=%d,got=%s,want=%s\n", name, rep, i, wc_ev[i].idx, g, w);
    }
    w7_log("T64BENCH,X5_WCHECK,case=%s,rep=%u,packs=%u,cmds=%u,cpu_mismatch=%u,sig_mismatch=%u,rereads=%u,recovered=%u,fail=%u,inject=%u,fast_sets=%u,inject_mode=%u,inj_step=%u,inj_layer=%u,inj_mat=%u,inj_word=%u\n",
           name, rep, wc_cnt.packs, wc_cnt.cmds, wc_cnt.cpu_mismatch, wc_cnt.sig_mismatch, wc_cnt.rereads, wc_cnt.recovered,
           wc_cnt.fail, wc_cnt.inject, wc_cnt.fast_sets, (unsigned)X5V6_WCHECK_INJECT, (unsigned)X5V6_WCHECK_INJ_STEP,
           (unsigned)X5V6_WCHECK_INJ_LAYER, (unsigned)X5V6_WCHECK_INJ_MAT, (unsigned)X5V6_WCHECK_INJ_WORD);
}
