/* Per-pack weight check, part 1 (X5V6_WCHECK builds only; included by x5v6_main.c just before rsp_gemv).
 * Design and registered prediction: docs/research_notes/2026-10-24_fast_pi_per_pack_check_integration_design_v1.md.
 * Directory layout (builder: benchmarks/n64/wcheck_v1/wcheck_directory.py): per layer 352 B = 7 x 48 B RSP lane-sum
 * signatures of the matrix codes, then the CPU Fletcher-64 (s1, s2 big-endian u64) over the seven scale ranges and the
 * CPU tail (norms, step embeds). Part 2 (x5v6_wcheck_recover.h) holds everything that needs the ring/chain/PI helpers. */
#define WC_ENTRY_BYTES 352u
#define WC_SIG_BYTES 48u
#define WC_DIR_BYTES (LAYERS_PER_GROUP * WC_ENTRY_BYTES)
typedef struct { uint32_t packs, cmds, cpu_mismatch, sig_mismatch, rereads, recovered, fail, inject, fast_sets; } wc_stats_t;
static wc_stats_t wc_cnt;
static uint8_t wc_dir[X5_GROUPS][WC_DIR_BYTES] __attribute__((aligned(16)));
static uint8_t wc_sig[64] __attribute__((aligned(64)));   /* RSP DMA target (48 B used); own cache lines */
static bool wc_recover_idx(int idx);
static void wc_inject_gemv(int idx);
/* Index of m in model.w, or -1 for matrices outside it (resident head, Engram), which are not checked. */
static int wc_mat_index(const e_mat *m) {
    ptrdiff_t d = m - &model.w[0][0];
    if (d < 0 || d >= (ptrdiff_t)(sizeof(model.w) / sizeof(model.w[0][0]))) return -1;
    return (int)d;
}
static bool wc_sig_ok(int idx) {
    unsigned layer = (unsigned)idx / E_NMAT, mat = (unsigned)idx % E_NMAT;
    const uint8_t *want = wc_dir[layer / LAYERS_PER_GROUP] + (layer % LAYERS_PER_GROUP) * WC_ENTRY_BYTES + mat * WC_SIG_BYTES;
    if (!memcmp(wc_sig, want, WC_SIG_BYTES)) return true;
    static unsigned logged;   /* evidence for the first few mismatches of a run: got (RSP) vs want (directory) */
    if (logged++ < 4) {
        char g[2 * WC_SIG_BYTES + 1], w[2 * WC_SIG_BYTES + 1];
        for (unsigned i = 0; i < WC_SIG_BYTES; ++i) {
            snprintf(g + 2 * i, 3, "%02x", wc_sig[i]); snprintf(w + 2 * i, 3, "%02x", want[i]);
        }
        X5_STEP_FAIL("wcheck_sig_got", "idx=%d,v=%s", idx, g);
        X5_STEP_FAIL("wcheck_sig_want", "idx=%d,v=%s", idx, w);
    }
    return false;
}
