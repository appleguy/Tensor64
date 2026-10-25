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
/* Evidence for the first few mismatches of a case (got = RSP signature, want = directory), printed by wc_log_case after the
 * timed window; not X5_STEP_FAIL, whose in-window latch keeps only the first error and would hide the real failure record. */
typedef struct { int idx; uint8_t got[WC_SIG_BYTES], want[WC_SIG_BYTES]; } wc_ev_t;
static wc_ev_t wc_ev[4];
static unsigned wc_ev_n;
static bool wc_sig_ok(int idx) {
    unsigned layer = (unsigned)idx / E_NMAT, mat = (unsigned)idx % E_NMAT;
    const uint8_t *want = wc_dir[layer / LAYERS_PER_GROUP] + (layer % LAYERS_PER_GROUP) * WC_ENTRY_BYTES + mat * WC_SIG_BYTES;
    if (!memcmp(wc_sig, want, WC_SIG_BYTES)) return true;
    if (wc_ev_n < 4) {
        wc_ev_t *e = &wc_ev[wc_ev_n++];
        e->idx = idx; memcpy(e->got, wc_sig, WC_SIG_BYTES); memcpy(e->want, want, WC_SIG_BYTES);
    }
    return false;
}
