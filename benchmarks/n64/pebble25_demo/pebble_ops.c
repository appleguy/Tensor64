/* Pebble operator bodies: Mamba2 step, GQA step with absolute RoPE, tied head.
 *
 * Semantics follow pebble_ref.py exactly (that file is the parity oracle):
 *   - Mamba2 ngroups=1, D_has_hdim=False, norm_before_gate=False:
 *       y = (state*exp(dt*A) + dt*B*x) contracted with C, plus D*x
 *       out = rmsnorm(y*siLU(z), norm_w, eps=1e-5) @ out_proj
 *   - attention: pre-norm q/k/v, absolute-position RoPE on q and k, causal
 *     softmax, then residual, then a separate pre-norm GELU(exact) MLP block.
 *   - final: rmsnorm(x, lnf, eps=1e-6) @ wte^T  (head is tied to wte) */

#include <libdragon.h>
#include <math.h>
#include <string.h>

#include "pebble_internal.h"
#include "pebble_rsp.h"

#ifndef PEBBLE_SCAN_VERIFY
#define PEBBLE_SCAN_VERIFY 0
#endif
#ifndef PEBBLE_SCAN_VERIFY_HEADS
#define PEBBLE_SCAN_VERIFY_HEADS 114
#endif
#ifndef PEBBLE_SCAN_RSP
#define PEBBLE_SCAN_RSP 1   /* 0: same arithmetic on the CPU (A/B for DMA/RSP cost) */
#endif

#if defined(T64_GUEST) && PEBBLE_RSP && PEBBLE_RSP_SCAN == 3
#include "pebble_scan_wrap.h"
#endif

#define PB_EPS_NORM 1e-6f
#define PB_EPS_GATE 1e-5f

#ifndef PEBBLE_RSP_SCAN
#define PEBBLE_RSP_SCAN 0
#endif

#if PEBBLE_RSP_SCAN
/* Fixed-point Mamba2 scan, exact model of the RSP kernel.
 *
 * State is S11.20 int32 (2^-20 quantum) held in the ssm_state buffer.  Per
 * head: dA is Q16 (u32, 65536 allowed for dA = 1); B and C are int16 block
 * floats with one scale per row block:
 *   Bq[j] = round(wx*B[j] / ub),  ub = max|wx*B[j]| / 32767
 *   K     = round(ub * 2^36)                       (int32)
 *   st'   = sat32((st*dA16 + Bq[j]*K + 2^15) >> 16)
 *   dot   = sum st'*Cq[j]                          (int64, exact)
 *   acc   = dot * 2^-20 * uc,  uc = max|C| / 32767
 * One rounding per update, saturating never wrapping.  This is the guest
 * kernel's arithmetic; the host runs it as C so token ids gate the kernel. */
#define PB_SSM_MAX 256u
#define PB_SSM_KF  68719476736.0    /* 2^36 */

static uint64_t s_scan_prep_ticks;  /* B/C quantize + K prep, CPU, per token */
static uint64_t s_sp_table, s_sp_k, s_sp_q, s_sp_wb, s_sp_inv;
uint64_t pb_scan_table_ticks(void) { return s_sp_table; }
uint64_t pb_scan_k_ticks(void) { return s_sp_k; }
uint64_t pb_scan_q_ticks(void) { return s_sp_q; }
uint64_t pb_scan_wb_ticks(void) { return s_sp_wb; }
uint64_t pb_scan_inv_ticks(void) { return s_sp_inv; }
static uint64_t s_scan_kernel_ticks;/* state update + dot */
uint64_t pb_scan_prep_ticks(void) { return s_scan_prep_ticks; }
uint64_t pb_scan_kernel_ticks(void) { return s_scan_kernel_ticks; }

/* Range watch: the kernel's K saturates outside |wx*max|B|| <= 1024. */
static float s_ssm_max_mb;
static uint32_t s_ssm_da_clamp, s_ssm_state_sat, s_ssm_k_clamp;
static int32_t s_ssm_max_state, s_ssm_max_dotq;
float pb_scan_max_mb(void) { return s_ssm_max_mb; }
uint32_t pb_scan_da_clamps(void) { return s_ssm_da_clamp; }
uint32_t pb_scan_state_sats(void) { return s_ssm_state_sat; }
uint32_t pb_scan_k_clamps(void) { return s_ssm_k_clamp; }
int32_t pb_scan_max_state(void) { return s_ssm_max_state; }
int32_t pb_scan_max_dotq(void) { return s_ssm_max_dotq; }

static int32_t pb_ssm_sat32(int64_t v)
{
    if (v > 2147483647LL)
        return 2147483647LL;
    if (v < -2147483647LL - 1LL)
        return -2147483647LL - 1LL;
    return (int32_t)v;
}

/* Round to nearest (ties to even) in one FP convert: the guest's lrintf
 * is an out-of-line call.  cvt.w.s uses the FPU's default rounding, the
 * mode lrintf reads. */
static inline int32_t scan_round(float v)
{
#if defined(T64_GUEST)
    float t;
    int32_t n;
    __asm__("cvt.w.s %0,%1" : "=f"(t) : "f"(v));
    __asm__("mfc1 %0,%1" : "=r"(n) : "f"(t));
    return n;
#else
    return (int32_t)lrintf(v);
#endif
}

static int16_t pb_ssm_i16(int32_t v)
{
    if (v > 32767)
        return 32767;
    if (v < -32768)
        return -32768;
    return (int16_t)v;
}

static int32_t pb_ssm_k32(double v)
{
    if (v > 2147483647.0)
        return 2147483647;
    if (v < -2147483648.0)
        return -2147483648;
    return (int32_t)lrint(v);
}
#endif

/* Mamba2 scan time (state update + C dot), reported per token. */
static uint64_t s_scan_ticks;
uint64_t pb_scan_ticks(void) { return s_scan_ticks; }
#if !PEBBLE_RSP_SCAN
uint64_t pb_scan_prep_ticks(void) { return 0; }
uint64_t pb_scan_kernel_ticks(void) { return s_scan_ticks; }
uint64_t pb_scan_table_ticks(void) { return 0; }
uint64_t pb_scan_k_ticks(void) { return 0; }
uint64_t pb_scan_q_ticks(void) { return 0; }
uint64_t pb_scan_wb_ticks(void) { return 0; }
uint64_t pb_scan_inv_ticks(void) { return 0; }
float pb_scan_max_mb(void) { return 0.0f; }
uint32_t pb_scan_da_clamps(void) { return 0; }
uint32_t pb_scan_state_sats(void) { return 0; }
uint32_t pb_scan_k_clamps(void) { return 0; }
int32_t pb_scan_max_state(void) { return 0; }
int32_t pb_scan_max_dotq(void) { return 0; }
#endif

static float pb_silu(float v)
{
    /* Below -ln(FLT_MAX), expf(-v) overflows, which traps on the VR4300.
     * Return what IEEE v / (1 + inf) gives on the host: -0. */
    if (v < -0x1.62e42ep6f)
        return -0.0f;
    return v / (1.0f + expf(-v));
}

static float pb_softplus(float v)
{
    /* log1p(exp(v)) with the v>20 tail reduced to v (error < 2e-9). */
    return v > 20.0f ? v : log1pf(expf(v));
}

static float pb_gelu_exact(float v)
{
    return 0.5f * v * (1.0f + erff(v * 0.70710678118654752f));
}

void pb_rmsnorm(const float *x, const float *w, float *out,
                       uint32_t n, float eps)
{
    float ss = 0.0f, inv;
    uint32_t i;
    for (i = 0; i < n; i++) {
        ss += x[i] * x[i];
        if ((i & 63u) == 63u)
            pb_stream_pump();
    }
    inv = 1.0f / sqrtf(ss / (float)n + eps);
    for (i = 0; i < n; i++)
        out[i] = x[i] * inv * w[i];
}

#if defined(T64_GUEST) && PEBBLE_RSP && PEBBLE_RSP_SCAN == 3
static int16_t pb_scan_bq[2][PB_SCAN_ROWS * 128u]
    __attribute__((aligned(16)));
static uint8_t pb_scan_aux[2][PB_SCAN_AUX_BYTES] __attribute__((aligned(16)));
static int16_t pb_scan_btab[2][128] __attribute__((aligned(16)));
static float pb_scan_uc;                 /* C is shared: quantize once */
static float pb_scan_maxb;
static bool pb_scan_const_ready;
static int pb_scan_fence;                /* head still in flight, 0 = none */
static uint32_t pb_scan_fhead, pb_scan_fslot;
#if PEBBLE_SCAN_VERIFY
static int32_t pb_scan_vst[2][PB_SCAN_ROWS * 128u];
static int64_t pb_scan_vdot[2][PB_SCAN_ROWS];
static uint32_t pb_scan_vheads, pb_scan_vstate_bad, pb_scan_vdot_bad;
static int32_t pb_scan_vmax_diff;
static uint32_t pb_scan_vbq_bad, pb_scan_vbq_row, pb_scan_vbq_j;
static int32_t pb_scan_vbq_got, pb_scan_vbq_ref;
#endif

/* Wait for the in-flight head, invalidate what the RSP wrote, and turn its
 * dots into y.  The caller preps the next head first, so the RSP works
 * while the CPU quantizes. */
static void pb_scan_drain(float *y, const float *feat, const float *dskip,
                          float uc, uint32_t hd, uint32_t n, float *ssm_base)
{
    uint32_t fh = pb_scan_fhead, fs = pb_scan_fslot;
    uint32_t tw, tinv, p;
    uint8_t *fst;
    if (pb_scan_fence <= 0)
        return;
    tw = TICKS_READ();
    while (!pebble_scan_ready(pb_scan_fence))
        pb_stream_pump();
    pebble_scan_wait_fence(pb_scan_fence);
    pb_scan_fence = 0;
    fst = (uint8_t *)ssm_base + (size_t)fh * hd * n * 4u;
    tinv = TICKS_READ();
    data_cache_hit_invalidate(fst, (size_t)hd * n * 4u);
    data_cache_hit_invalidate(pb_scan_aux[fs] + PB_SCAN_DOT_OFF,
                              PB_SCAN_ROWS * 8u);
    s_sp_inv += TICKS_READ() - tinv;
    for (p = 0; p < hd; p++) {
        float xv = feat[fh * hd + p];
        int64_t dot = ((const int64_t *)(const void *)
                       (pb_scan_aux[fs] + PB_SCAN_DOT_OFF))[p];
        int32_t dotq = (int32_t)(dot >> 20);
        int32_t ad = dotq < 0 ? -dotq : dotq;
        if (ad > s_ssm_max_dotq)
            s_ssm_max_dotq = ad;
        y[fh * hd + p] = (float)((double)dot / 1048576.0 * (double)uc) +
                         dskip[fh] * xv;
    }
#if PEBBLE_SCAN_VERIFY
    if (pb_scan_vheads < PEBBLE_SCAN_VERIFY_HEADS) {
        uint32_t vp, vj;
        for (vp = 0; vp < PB_SCAN_ROWS; vp++) {
            const uint16_t *lo = (const uint16_t *)(const void *)
                (fst + (size_t)vp * 512u);
            const uint16_t *hi = (const uint16_t *)(const void *)
                (fst + (size_t)vp * 512u + 256u);
            int64_t rsp_dot = ((const int64_t *)(const void *)
                               (pb_scan_aux[fs] + PB_SCAN_DOT_OFF))[vp];
            if (rsp_dot != pb_scan_vdot[fs][vp])
                pb_scan_vdot_bad++;
            for (vj = 0; vj < 128u; vj++) {
                int32_t st_rsp = (int32_t)(((uint32_t)hi[vj] << 16) |
                                           (uint32_t)lo[vj]);
                int32_t st_cpu = pb_scan_vst[fs][vp * 128u + vj];
                if (st_rsp != st_cpu) {
                    int32_t d = st_rsp - st_cpu;
                    if (d < 0)
                        d = -d;
                    if (d > pb_scan_vmax_diff)
                        pb_scan_vmax_diff = d;
                    pb_scan_vstate_bad++;
                }
            }
        }
        pb_scan_vheads++;
        if (pb_scan_vheads == PEBBLE_SCAN_VERIFY_HEADS) {
            debugf("T64BENCH,SCAN_VERIFY,heads=%u,rows=%u,"
                   "state_bad=%u,dot_bad=%u,max_state_diff=%d,"
                   "bq_bad=%u,bq_row=%u,bq_j=%u,bq_got=%d,"
                   "bq_ref=%d\n",
                   (unsigned)pb_scan_vheads,
                   (unsigned)(pb_scan_vheads * PB_SCAN_ROWS),
                   (unsigned)pb_scan_vstate_bad,
                   (unsigned)pb_scan_vdot_bad,
                   (int)pb_scan_vmax_diff,
                   (unsigned)pb_scan_vbq_bad,
                   (unsigned)pb_scan_vbq_row,
                   (unsigned)pb_scan_vbq_j,
                   (int)pb_scan_vbq_got,
                   (int)pb_scan_vbq_ref);
        }
    }
#endif
    s_scan_kernel_ticks += TICKS_READ() - tw;
}
#endif /* T64_GUEST && PEBBLE_RSP && PEBBLE_RSP_SCAN == 3 */

/* ---------------------------------------------------------------- mamba2 */

bool pb_mamba_step(pb_model *m, uint32_t layer, uint32_t mi)
{
    const pb_header *h = &m->h;
    const uint32_t dm = h->d_model, inner = h->d_inner, n = h->d_state;
    const uint32_t conv_dim = pb_conv_dim(h), hd = h->mamba_headdim;
    const uint32_t heads = (uint32_t)m->heads;
    const float *ln = pb_resident(m, m->idx[layer][PB_SLOT_LN]);
    const float *gn = pb_resident(m, m->idx[layer][PB_SLOT_NORM]);
    const float *a_exp = m->a_exp + (size_t)mi * heads;
    const float *dskip = pb_resident(m, m->idx[layer][PB_SLOT_D]);
    const float *cb = pb_resident(m, m->idx[layer][PB_SLOT_CONV_B]);
    const float *cw = pb_resident(m, m->idx[layer][PB_SLOT_CONV_W]);
    const float *dtb = pb_resident(m, m->idx[layer][PB_SLOT_DT]);
    float *conv_state = m->conv_state + (size_t)mi * conv_dim * h->d_conv;
    float *ssm = m->ssm_state + (size_t)mi * heads * hd * n;
    float *x = m->w.x;
    float *mix = m->w.mix, *feat = m->w.feat, *y = m->w.y, *z = m->w.z;
    float *raw, *dt0;
    uint32_t d, hh, p, j, cpos, rj;

    if (!ln || !gn || !a_exp || !dskip || !cb || !cw || !dtb)
        return false;

    pb_rmsnorm(x, ln, m->w.norm, dm, PB_EPS_NORM);
    if (!pb_matvec(m, &m->tensors[m->idx[layer][PB_SLOT_IN]], m->w.norm, mix))
        return false;

    /* in_proj order is [z, x, B, C, dt] */
    memcpy(z, mix, inner * sizeof(float));
    raw = mix + inner;
    dt0 = mix + 2u * inner + 2u * n;

    /* Ring buffer: the newest sample lands at position % d_conv, and the
     * convolution reads oldest-to-newest from there. Same summation order as
     * the old shift, so the result is bit-identical; no memmove. */
    cpos = m->position % h->d_conv;
    for (d = 0; d < conv_dim; d++) {
        float acc = cb[d];
        float *row = conv_state + (size_t)d * h->d_conv;
        pb_stream_pump();
        row[cpos] = raw[d];
        rj = cpos + 1u;
        if (rj == h->d_conv)
            rj = 0;
        for (j = 0; j < h->d_conv; j++) {
            acc += row[rj] * cw[d * h->d_conv + j];
            if (++rj == h->d_conv)
                rj = 0;
        }
        feat[d] = pb_silu(acc);
    }

    {
    const uint32_t scan_t0 = TICKS_READ();
#if PEBBLE_RSP_SCAN == 1 || PEBBLE_RSP_SCAN >= 3
    int32_t *st = (int32_t *)ssm;
    int16_t Bq[PB_SSM_MAX], Cq[PB_SSM_MAX];
    int16_t scan_btab[2][128];
    float scan_maxB = 0.0f;
    int32_t Krow[PB_SSM_MAX];
    if (n > PB_SSM_MAX || hd > PB_SSM_MAX)
        return false;
#elif PEBBLE_RSP_SCAN == 2
    if (n > PB_SSM_MAX)
        return false;
#endif
    for (hh = 0; hh < heads; hh++) {
#if PEBBLE_RSP_SCAN == 1
        pb_pi_phase_set(2);
#endif
        float dt = pb_softplus(dt0[hh] + dtb[hh]);
        float dA = expf(dt * -a_exp[hh]);
        const float *B = feat + inner;
        const float *C = feat + inner + n;
#if PEBBLE_RSP_SCAN == 1
        float mc = 0.0f, uc;
        uint32_t dA16 = (uint32_t)((double)dA * 65536.0 + 0.5);
        uint32_t tp;

        if (dA16 > 65535u) {
            dA16 = 65535u;      /* u16 decay; dA = 1 saturates */
            s_ssm_da_clamp++;
        }
        tp = TICKS_READ();
        for (j = 0; j < n; j++) {
            float ac = fabsf(C[j]);
            if (ac > mc) mc = ac;
        }
        uc = mc > 0.0f ? mc / 32767.0f : 1.0f;
        for (j = 0; j < n; j++)
            Cq[j] = pb_ssm_i16((int32_t)lrintf(C[j] / uc));
        s_scan_prep_ticks += TICKS_READ() - tp;
        for (p = 0; p < hd; p++) {
            float xv = feat[hh * hd + p];
            int32_t *sp = st + ((size_t)hh * hd + p) * n;
            float wx = dt * xv;
            float mb = 0.0f, ub;
            int64_t dot = 0;
            int32_t K;

            tp = TICKS_READ();
            for (j = 0; j < n; j++) {
                float b = fabsf(wx * B[j]);
                if (b > mb) mb = b;
            }
            if (mb > s_ssm_max_mb)
                s_ssm_max_mb = mb;
            ub = mb > 0.0f ? mb / 32767.0f : 1.0f;
            for (j = 0; j < n; j++)
                Bq[j] = pb_ssm_i16((int32_t)lrintf(wx * B[j] / ub));
            {
                double kd = (double)ub * PB_SSM_KF;
                if (kd > 2147483647.0 || kd < -2147483648.0)
                    s_ssm_k_clamp++;
                K = pb_ssm_k32(kd);
            }
            Krow[p] = K;
            s_scan_prep_ticks += TICKS_READ() - tp;
            {
            const uint32_t tk = TICKS_READ();
            for (j = 0; j < n; j++) {
                int64_t s = (int64_t)sp[j] * (int64_t)dA16 +
                            (int64_t)Bq[j] * (int64_t)K;
                s = (s + 32768) >> 16;
                if (s > 2147483647LL || s < -2147483648LL) {
                    s_ssm_state_sat++;
                    s = pb_ssm_sat32(s);
                }
                sp[j] = (int32_t)s;
                dot += (int64_t)sp[j] * (int64_t)Cq[j];
            }
            {
                float acc = (float)((double)dot / 1048576.0 * (double)uc);
                y[hh * hd + p] = acc + dskip[hh] * xv;
            }
            s_scan_kernel_ticks += TICKS_READ() - tk;
            }
        }
#elif PEBBLE_RSP_SCAN == 2
        for (p = 0; p < hd; p++) {
            float xv = feat[hh * hd + p];
            float *sp = ssm + ((size_t)hh * hd + p) * n;
            float wx = dt * xv;
            float spold[PB_SSM_MAX];
            float acc = 0.0f;
            const uint32_t tk = TICKS_READ();

            memcpy(spold, sp, n * sizeof(float));
            for (j = 0; j < n; j++) {
                sp[j] = sp[j] * dA + wx * B[j];
                acc += sp[j] * C[j];
            }
            {
                float mb = 0.0f, mc = 0.0f, ub, uc;
                const double q = 1048576.0;
                double a16 = floor((double)dA * 65536.0 + 0.5) / 65536.0;
                long long dot = 0;
                for (j = 0; j < n; j++) {
                    float b = fabsf(wx * B[j]), c = fabsf(C[j]);
                    if (b > mb) mb = b;
                    if (c > mc) mc = c;
                }
                if (mb > s_ssm_max_mb)
                    s_ssm_max_mb = mb;
                ub = mb > 0.0f ? mb / 32767.0f : 1.0f;
                uc = mc > 0.0f ? mc / 32767.0f : 1.0f;
                for (j = 0; j < n; j++) {
                    double st = (double)spold[j] * a16
                              + (double)lrintf(wx * B[j] / ub) * (double)ub;
                    st = floor(st * q + 0.5);
                    if (st > 2147483647.0) st = 2147483647.0;
                    if (st < -2147483648.0) st = -2147483648.0;
                    sp[j] = (float)(st / q);
                    dot += (long long)st * (long long)lrintf(C[j] / uc);
                }
                acc = (float)((double)dot / q * (double)uc);
            }
            y[hh * hd + p] = acc + dskip[hh] * xv;
            s_scan_kernel_ticks += TICKS_READ() - tk;
        }
#elif PEBBLE_RSP_SCAN == 3
#if defined(T64_GUEST) && PEBBLE_RSP
        /* Guest: the rsplib mamba_scan_v4 RSP block updates the planar state
         * and returns exact dots.  Double buffered per head: head hh is
         * prepped into its own bq/aux slot while head hh-1's command still
         * runs, so the CPU quantise hides under the kernel (the PI ring pump
         * keeps the weight stream moving during the wait).  Arithmetic,
         * clamps and rounding are those of the host model below (bit-exact
         * contract is rsplib/test/check_scan_v4.py). */
        uint32_t slot = hh & 1u;
        int16_t *bqp = pb_scan_bq[slot];
        uint8_t *auxb = pb_scan_aux[slot];
        uint8_t *rc = auxb + PB_SCAN_RC_OFF;
        uint8_t *state_head = (uint8_t *)ssm + (size_t)hh * hd * n * 4u;
        float mc = 0.0f, uc;
        int32_t dA15 = (int32_t)((double)dA * 32768.0 + 0.5);
        uint32_t tp;

        if (n != 128u || hd != PB_SCAN_ROWS)
            return false;
        if (dA15 > 32767) {
            dA15 = 32767;
            s_ssm_da_clamp++;
        }
        if (!pb_scan_const_ready) {
            uint32_t si;
            for (si = 0; si < 2u; si++) {
                uint16_t *k = (uint16_t *)(void *)(pb_scan_aux[si] +
                                                   PB_SCAN_K_OFF);
                static const uint16_t cst[4] = {
                    0x0001u, 0x4000u, 0x3FFFu, 0xC000u
                };
                uint32_t ci, cj;
                for (ci = 0; ci < 4u; ci++)
                    for (cj = 0; cj < 8u; cj++)
                        k[8u * ci + cj] = cst[ci];
            }
            pb_scan_const_ready = true;
        }
        if (hh == 0u) {
            /* Once per layer: C scale/Cq and the B table for both slots. */
            uint32_t si;
            uint32_t ts = TICKS_READ();
            float maxB = 0.0f;
            pb_scan_fence = 0;
            mc = 0.0f;
            for (j = 0; j < n; j++) {
                float ac = fabsf(C[j]);
                if (ac > mc) mc = ac;
            }
            pb_scan_uc = mc > 0.0f ? mc / 32767.0f : 1.0f;
            for (si = 0; si < 2u; si++) {
                int16_t *cq = (int16_t *)(void *)(pb_scan_aux[si] +
                                                  PB_SCAN_CQ_OFF);
                for (j = 0; j < n; j++)
                    cq[j] = pb_ssm_i16((int32_t)lrintf(C[j] / pb_scan_uc));
            }
            for (j = 0; j < n; j++) {
                float a = fabsf(B[j]);
                if (a > maxB) maxB = a;
            }
            pb_scan_maxb = maxB;
            if (maxB > 0.0f) {
                const float imax = 1.0f / maxB;
                for (j = 0; j < n; j++) {
                    int16_t qv = pb_ssm_i16(scan_round(B[j] * imax *
                                                      32767.0f));
                    pb_scan_btab[0][j] = qv;
                    pb_scan_btab[1][j] = (int16_t)(-qv);
                }
            } else {
                for (j = 0; j < n; j++) {
                    pb_scan_btab[0][j] = 0;
                    pb_scan_btab[1][j] = 0;
                }
            }
            s_sp_table += TICKS_READ() - ts;
        }
        uc = pb_scan_uc;
        tp = TICKS_READ();
#if !PEBBLE_CPU_WORK_SKIP
        for (p = 0; p < hd; p++) {
            float xv = feat[hh * hd + p];
            float wx = dt * xv;
            float mb, ub;
            int32_t K = 0;
            int16_t *bqp2 = bqp + (size_t)p * n;
            uint8_t *r = rc + (size_t)p * 8u;

            mb = fabsf(wx) * pb_scan_maxb;
            if (mb > s_ssm_max_mb)
                s_ssm_max_mb = mb;
            ub = mb > 0.0f ? mb / 32767.0f : 0.0f;
            if (ub > 0.0f) {
                double kd = (double)ub * 34359738368.0;   /* 2^35 */
                if (kd > 1073741824.0) {
                    kd = 1073741824.0;
                    s_ssm_k_clamp++;
                }
                K = pb_ssm_k32(kd);
            }
            if (K > 0) {
                /* Every row of a head is the same table up to wx's sign:
                 * |wx|/ub is 32767 in exact arithmetic, so the float
                 * quantise runs once per layer, not per row. */
                const int16_t *bt = pb_scan_btab[wx < 0.0f ? 1 : 0];
                const uint64_t *src = (const uint64_t *)(const void *)bt;
                uint64_t *dst = (uint64_t *)(void *)bqp2;
                for (j = 0; j < 32u; j++)
                    dst[j] = src[j];
            } else {
                for (j = 0; j < n; j++)
                    bqp2[j] = 0;
            }
            r[0] = (uint8_t)(dA15 >> 8);
            r[1] = (uint8_t)dA15;
            r[2] = 0u;
            r[3] = 0u;
            r[4] = (uint8_t)(K >> 24);
            r[5] = (uint8_t)(K >> 16);
            r[6] = (uint8_t)(K >> 8);
            r[7] = (uint8_t)K;
        }
#endif /* !PEBBLE_CPU_WORK_SKIP */
        s_sp_q += TICKS_READ() - tp;
        s_scan_prep_ticks += TICKS_READ() - tp;
        pb_pi_phase_set(3);
#if PEBBLE_SCAN_VERIFY
        if (pb_scan_vheads < PEBBLE_SCAN_VERIFY_HEADS) {
            /* Every row's Bq against the reference expression, so a
             * shared-table slip shows up at its own (row, j). */
            uint32_t vp, vj;
            for (vp = 0; vp < PB_SCAN_ROWS; vp++) {
                const uint8_t *rr = rc + (size_t)vp * 8u;
                const int16_t *bc = bqp + (size_t)vp * n;
                int32_t kk = (int32_t)(((uint32_t)rr[4] << 24) |
                                       ((uint32_t)rr[5] << 16) |
                                       ((uint32_t)rr[6] << 8) |
                                       (uint32_t)rr[7]);
                float wv = dt * feat[hh * hd + vp];
                double ubq = (double)kk / 34359738368.0;
                if (ubq <= 0.0)
                    continue;
                for (vj = 0; vj < 128u; vj++) {
                    int32_t ref = pb_scan_btab[wv < 0.0f ? 1 : 0][vj];
                    if (ref != bc[vj]) {
                        pb_scan_vbq_bad++;
                        if (pb_scan_vbq_bad == 1u) {
                            pb_scan_vbq_row = vp;
                            pb_scan_vbq_j = vj;
                            pb_scan_vbq_got = bc[vj];
                            pb_scan_vbq_ref = ref;
                        }
                    }
                }
            }
        }
        if (pb_scan_vheads < PEBBLE_SCAN_VERIFY_HEADS) {
            /* The same rc/Bq/Cq/state through the host mode-3 row model,
             * against the pre-update state; compared when dots come back. */
            uint32_t vp, vj;
            int16_t *cq = (int16_t *)(void *)(auxb + PB_SCAN_CQ_OFF);
            for (vp = 0; vp < PB_SCAN_ROWS; vp++) {
                const uint16_t *lo = (const uint16_t *)(const void *)
                    (state_head + (size_t)vp * 512u);
                const uint16_t *hi = (const uint16_t *)(const void *)
                    (state_head + (size_t)vp * 512u + 256u);
                const int16_t *bc = bqp + (size_t)vp * n;
                const uint8_t *rr = rc + (size_t)vp * 8u;
                int32_t kk = (int32_t)(((uint32_t)rr[4] << 24) |
                                       ((uint32_t)rr[5] << 16) |
                                       ((uint32_t)rr[6] << 8) |
                                       (uint32_t)rr[7]);
                int64_t vdot = 0;
                for (vj = 0; vj < 128u; vj++) {
                    int32_t st0 = (int32_t)(((uint32_t)hi[vj] << 16) |
                                            (uint32_t)lo[vj]);
                    int64_t s64 = (int64_t)st0 * (int64_t)dA15 +
                                  (int64_t)bc[vj] * (int64_t)kk;
                    s64 = (s64 + 16384) >> 15;
                    if (s64 > 1073741824LL)
                        s64 = 1073741824LL;
                    else if (s64 < -1073741824LL)
                        s64 = -1073741824LL;
                    pb_scan_vst[slot][vp * 128u + vj] = (int32_t)s64;
                    vdot += s64 * (int64_t)cq[vj];
                }
                pb_scan_vdot[slot][vp] = vdot;
            }
        }
#endif
        /* The RSP DMAs state, Bq and aux in and the dots back.  The CPU
         * holds dirty lines for the state (pb_reset zeroed it) and for aux
         * (Cq/rc), so flush before and invalidate after, or the dots read
         * back stale.  Head hh-1 is still in flight: drain it now, after
         * this head's prep, so the two overlap. */
#if PEBBLE_SCAN_RSP
        pb_scan_drain(y, feat, dskip, uc, hd, n, ssm);
        {
            uint32_t twb = TICKS_READ();
            int fence;
            data_cache_hit_writeback(state_head, (size_t)hd * n * 4u);
            data_cache_hit_writeback(bqp, PB_SCAN_ROWS * 128u * 2u);
            data_cache_hit_writeback(auxb, PB_SCAN_AUX_BYTES);
            s_sp_wb += TICKS_READ() - twb;
            fence = pebble_scan_submit_fenced(state_head, bqp, auxb);
            if (fence <= 0)
                return false;
            pb_scan_fence = fence;
            pb_scan_fhead = hh;
            pb_scan_fslot = slot;
        }
        if (hh + 1u == heads)
            pb_scan_drain(y, feat, dskip, uc, hd, n, ssm);
        pb_pi_phase_set(0);
#else
        {
            /* Same arithmetic as the RSP block, on the CPU, so the RSP keeps
             * only the GEMV ring.  A/B for who owns the critical path. */
            const uint32_t tk = TICKS_READ();
            const int16_t *cq = (const int16_t *)(const void *)
                (auxb + PB_SCAN_CQ_OFF);
            int32_t *stb = (int32_t *)(void *)ssm;
            for (p = 0; p < hd; p++) {
                int32_t *sp = stb + ((size_t)hh * hd + p) * n;
                const int16_t *bq = bqp + (size_t)p * n;
                const uint8_t *r = rc + (size_t)p * 8u;
                int32_t kk = (int32_t)(((uint32_t)r[4] << 24) |
                                       ((uint32_t)r[5] << 16) |
                                       ((uint32_t)r[6] << 8) |
                                       (uint32_t)r[7]);
                int64_t dot = 0;
                if ((p & 7u) == 0u)
                    pb_stream_pump();
                for (j = 0; j < n; j++) {
                    int64_t sv = (int64_t)sp[j] * (int64_t)dA15 +
                                 (int64_t)bq[j] * (int64_t)kk;
                    sv = (sv + 16384) >> 15;
                    if (sv > 1073741824LL)
                        sv = 1073741824LL;
                    else if (sv < -1073741824LL)
                        sv = -1073741824LL;
                    sp[j] = (int32_t)sv;
                    {
                        int64_t ar = sv < 0 ? -sv : sv;
                        if (ar > s_ssm_max_state)
                            s_ssm_max_state = ar;
                    }
                    dot += sv * (int64_t)cq[j];
                }
                {
                    int32_t dotq = (int32_t)(dot >> 20);
                    int32_t ad = dotq < 0 ? -dotq : dotq;
                    if (ad > s_ssm_max_dotq)
                        s_ssm_max_dotq = ad;
                }
                y[hh * hd + p] = (float)((double)dot / 1048576.0 *
                                         (double)uc) +
                                 dskip[hh] * feat[hh * hd + p];
            }
            s_scan_kernel_ticks += TICKS_READ() - tk;
        }
#endif
#else
        /* Kernel model: dA Q15, K in 2^-35 units clamped to +-2^30, state
         * clamped to +-2^23, dot emitted as floor(dot / 2^20).  This is
         * exactly what the RSP block computes (see rsplib mamba_scan_v4). */
        float mc = 0.0f, uc;
        int32_t dA15 = (int32_t)((double)dA * 32768.0 + 0.5);
        uint32_t tp;

        if (dA15 > 32767) {
            dA15 = 32767;
            s_ssm_da_clamp++;
        }
        tp = TICKS_READ();
        for (j = 0; j < n; j++) {
            float ac = fabsf(C[j]);
            if (ac > mc) mc = ac;
        }
        uc = mc > 0.0f ? mc / 32767.0f : 1.0f;
        for (j = 0; j < n; j++)
            Cq[j] = pb_ssm_i16((int32_t)lrintf(C[j] / uc));
        s_scan_prep_ticks += TICKS_READ() - tp;
        {
            scan_maxB = 0.0f;
            for (j = 0; j < n; j++) {
                float a = fabsf(B[j]);
                if (a > scan_maxB) scan_maxB = a;
            }
            if (scan_maxB > 0.0f) {
                const float imax = 1.0f / scan_maxB;
                for (j = 0; j < n; j++) {
                    int16_t qv = pb_ssm_i16(scan_round(B[j] * imax *
                                                      32767.0f));
                    scan_btab[0][j] = qv;
                    scan_btab[1][j] = (int16_t)(-qv);
                }
            } else {
                for (j = 0; j < n; j++) {
                    scan_btab[0][j] = 0;
                    scan_btab[1][j] = 0;
                }
            }
        }
        for (p = 0; p < hd; p++) {
            float xv = feat[hh * hd + p];
            int32_t *sp = st + ((size_t)hh * hd + p) * n;
            float wx = dt * xv;
            float mb, ub;
            int32_t K = 0;
            int64_t dot = 0;
            int32_t dotq;

            tp = TICKS_READ();
            mb = fabsf(wx) * scan_maxB;
            if (mb > s_ssm_max_mb)
                s_ssm_max_mb = mb;
            ub = mb > 0.0f ? mb / 32767.0f : 0.0f;
            if (ub > 0.0f) {
                double kd = (double)ub * 34359738368.0;   /* 2^35 */
                if (kd > 1073741824.0) {
                    kd = 1073741824.0;
                    s_ssm_k_clamp++;
                }
                K = pb_ssm_k32(kd);
            }
            if (K > 0) {
                const int16_t *bt = scan_btab[wx < 0.0f ? 1 : 0];
                for (j = 0; j < n; j++)
                    Bq[j] = bt[j];
            } else {
                for (j = 0; j < n; j++)
                    Bq[j] = 0;
            }
            s_scan_prep_ticks += TICKS_READ() - tp;
            {
            const uint32_t tk = TICKS_READ();
            for (j = 0; j < n; j++) {
                int64_t s = (int64_t)sp[j] * (int64_t)dA15 +
                            (int64_t)Bq[j] * (int64_t)K;
                int32_t r;
                s = (s + 16384) >> 15;
                if (s > 1073741824LL) {
                    s = 1073741824LL;   /* +2^30, the v4 kernel's edge */
                    s_ssm_state_sat++;
                } else if (s < -1073741824LL) {
                    s = -1073741824LL;
                    s_ssm_state_sat++;
                }
                r = (int32_t)s;
                {
                    int32_t ar = r < 0 ? -r : r;
                    if (ar > s_ssm_max_state)
                        s_ssm_max_state = ar;
                }
                sp[j] = r;
                dot += (int64_t)r * (int64_t)Cq[j];
            }
            dotq = (int32_t)(dot >> 20);
            {
                int32_t ad = dotq < 0 ? -dotq : dotq;
                if (ad > s_ssm_max_dotq)
                    s_ssm_max_dotq = ad;
            }
            {
                float acc = (float)((double)dot / 1048576.0 * (double)uc);
                y[hh * hd + p] = acc + dskip[hh] * xv;
            }
            s_scan_kernel_ticks += TICKS_READ() - tk;
            }
        }
#endif /* T64_GUEST RSP scan */
#else
        for (p = 0; p < hd; p++) {
            float xv = feat[hh * hd + p];
            float *sp = ssm + ((size_t)hh * hd + p) * n;
            float wx = dt * xv;
            float acc = 0.0f;
            pb_stream_pump();
            for (j = 0; j < n; j++) {
                sp[j] = sp[j] * dA + wx * B[j];
                acc += sp[j] * C[j];
            }
            y[hh * hd + p] = acc + dskip[hh] * xv;
        }
#endif
    }
    s_scan_ticks += TICKS_READ() - scan_t0;
    }

    for (j = 0; j < inner; j++) {
        z[j] = y[j] * pb_silu(z[j]);
        if ((j & 63u) == 63u)
            pb_stream_pump();
    }
    pb_rmsnorm(z, gn, m->w.gate, inner, PB_EPS_GATE);

    if (!pb_matvec(m, &m->tensors[m->idx[layer][PB_SLOT_OUT]], m->w.gate,
                   m->w.attn_out))
        return false;
    for (j = 0; j < dm; j++)
        x[j] += m->w.attn_out[j];
    return true;
}

/* -------------------------------------------------------------- attention */

static void pb_rope_inv_freq(float *out, uint32_t half, float theta)
{
    uint32_t i;
    for (i = 0; i < half; i++)
        out[i] = 1.0f / powf(theta, (float)(2u * i) / (float)(2u * half));
}

bool pb_attn_step(pb_model *m, uint32_t layer, uint32_t ai)
{
    const pb_header *h = &m->h;
    const uint32_t dm = h->d_model, heads = h->attn_heads;
    const uint32_t hd = pb_head_dim(h), half = hd / 2u;
    const uint32_t ctx = m->ctx;
    const float *ln1 = pb_resident(m, m->idx[layer][PB_SLOT_LN1]);
    const float *ln2 = pb_resident(m, m->idx[layer][PB_SLOT_LN2]);
#ifdef PB_KV_INT8
    int8_t *kvq = m->kvq + (size_t)ai * 2u * heads * ctx * hd;
    int8_t *kcacheq = kvq, *vcacheq = kvq + (size_t)heads * ctx * hd;
    float *ksall = m->kvscale + (size_t)ai * 2u * heads * ctx;
    float *kscache = ksall, *vscache = ksall + (size_t)heads * ctx;
#else
    float *kv = m->kv + (size_t)ai * 2u * heads * ctx * hd;
    float *kcache = kv, *vcache = kv + (size_t)heads * ctx * hd;
#endif
    float *x = m->w.x, *qkv = m->w.qkv, *out = m->w.attn_out, *mix = m->w.mix;
    float invfreq[64], qh[128];
    uint32_t len = m->kv_len[ai], t, hh, p, i;

    if (!ln1 || !ln2 || half > 64u || len >= ctx)
        return false;

    pb_rope_inv_freq(invfreq, half, 10000.0f);

    pb_rmsnorm(x, ln1, m->w.norm, dm, PB_EPS_NORM);
    if (!pb_matvec(m, &m->tensors[m->idx[layer][PB_SLOT_WQKV]], m->w.norm, qkv))
        return false;

    for (hh = 0; hh < heads; hh++) {
        float *q = qkv + hh * hd;
        float *k = qkv + dm + hh * hd;
        float *v = qkv + 2u * dm + hh * hd;
        for (i = 0; i < half; i++) {
            float ang = (float)m->position * invfreq[i];
            float c = cosf(ang), s = sinf(ang);
            float a = q[i], b = q[i + half];
            qh[i] = a * c - b * s;
            qh[i + half] = a * s + b * c;
        }
        for (i = 0; i < half; i++) {
            float ang = (float)m->position * invfreq[i];
            float c = cosf(ang), s = sinf(ang);
            float a = k[i], b = k[i + half];
            k[i] = a * c - b * s;
            k[i + half] = a * s + b * c;
        }
#ifdef PB_KV_INT8
        {
            int8_t *kc = kcacheq + ((size_t)hh * ctx + len) * hd;
            int8_t *vc = vcacheq + ((size_t)hh * ctx + len) * hd;
            float kamax = 0.0f, vamax = 0.0f, ks, vs;
            for (p = 0; p < hd; p++) {
                float ak = fabsf(k[p]), av = fabsf(v[p]);
                if (ak > kamax) kamax = ak;
                if (av > vamax) vamax = av;
            }
            ks = kamax > 0.0f ? kamax / 127.0f : 1.0f;
            vs = vamax > 0.0f ? vamax / 127.0f : 1.0f;
            kscache[(size_t)hh * ctx + len] = ks;
            vscache[(size_t)hh * ctx + len] = vs;
            for (p = 0; p < hd; p++) {
                float qk = k[p] / ks, qv = v[p] / vs;
                kc[p] = (int8_t)(qk >= 0.0f ? (int32_t)(qk + 0.5f) : (int32_t)(qk - 0.5f));
                vc[p] = (int8_t)(qv >= 0.0f ? (int32_t)(qv + 0.5f) : (int32_t)(qv - 0.5f));
            }
        }
#else
        memcpy(kcache + ((size_t)hh * ctx + len) * hd, k, hd * sizeof(float));
        memcpy(vcache + ((size_t)hh * ctx + len) * hd, v, hd * sizeof(float));
#endif
        for (p = 0; p < hd; p++)
            q[p] = qh[p];
    }

    for (hh = 0; hh < heads; hh++) {
        const float *q = qkv + hh * hd;
#ifdef PB_KV_INT8
        const int8_t *kbase = kcacheq + (size_t)hh * ctx * hd;
        const int8_t *vbase = vcacheq + (size_t)hh * ctx * hd;
        const float *ksb = kscache + (size_t)hh * ctx;
        const float *vsb = vscache + (size_t)hh * ctx;
#else
        const float *kbase = kcache + (size_t)hh * ctx * hd;
        const float *vbase = vcache + (size_t)hh * ctx * hd;
#endif
        float *w = mix;   /* scores scratch; mix holds >= 3*d_model >= ctx */
        float maxv = -1e30f, sum = 0.0f, scale = 1.0f / sqrtf((float)hd);
        for (t = 0; t <= len; t++) {
#ifdef PB_KV_INT8
            const int8_t *kt = kbase + (size_t)t * hd;
            float acc = 0.0f;
            for (p = 0; p < hd; p++)
                acc += q[p] * (float)kt[p];
            w[t] = acc * ksb[t] * scale;
#else
            const float *kt = kbase + (size_t)t * hd;
            float acc = 0.0f;
            for (p = 0; p < hd; p++)
                acc += q[p] * kt[p];
            w[t] = acc * scale;
#endif
            if (w[t] > maxv) maxv = w[t];
            pb_stream_pump();
        }
        for (t = 0; t <= len; t++) {
            w[t] = expf(w[t] - maxv);
            sum += w[t];
        }
        sum = 1.0f / sum;
        for (t = 0; t <= len; t++)
            w[t] *= sum;
        for (p = 0; p < hd; p++) {
            float acc = 0.0f;
            pb_stream_pump();
#ifdef PB_KV_INT8
            for (t = 0; t <= len; t++)
                acc += w[t] * vsb[t] * (float)vbase[(size_t)t * hd + p];
#else
            for (t = 0; t <= len; t++)
                acc += w[t] * vbase[(size_t)t * hd + p];
#endif
            out[hh * hd + p] = acc;
        }
    }
    m->kv_len[ai] = len + 1u;

    if (!pb_matvec(m, &m->tensors[m->idx[layer][PB_SLOT_WO]], out, mix))
        return false;
    for (i = 0; i < dm; i++)
        x[i] += mix[i];

    /* MLP block: pre-norm, exact GELU, residual. */
    pb_rmsnorm(x, ln2, m->w.norm, dm, PB_EPS_NORM);
    if (!pb_matvec(m, &m->tensors[m->idx[layer][PB_SLOT_FC1]], m->w.norm,
                   m->w.mlp))
        return false;
    for (i = 0; i < h->mlp_hidden; i++) {
        m->w.mlp[i] = pb_gelu_exact(m->w.mlp[i]);
        if ((i & 63u) == 63u)
            pb_stream_pump();
    }
    if (!pb_matvec(m, &m->tensors[m->idx[layer][PB_SLOT_FC2]], m->w.mlp, mix))
        return false;
    for (i = 0; i < dm; i++)
        x[i] += mix[i];
    return true;
}

/* ------------------------------------------------------------- one token */

bool pb_step(pb_model *m, uint16_t token)
{
    const pb_header *h = &m->h;
    const float *lnf;
    uint32_t l, mi = 0, ai = 0;

    if (token >= h->vocab)
        return false;
    if (!pb_row_decode(m, &m->tensors[m->idx_wte], token, m->w.x))
        return false;

    for (l = 0; l < h->n_layers; l++) {
        bool ok = pb_layer_is_attn(h, l) ? pb_attn_step(m, l, ai++)
                                       : pb_mamba_step(m, l, mi++);
        if (!ok)
            return false;
    }

    lnf = pb_resident(m, m->idx_lnf);
    if (!lnf)
        return false;
    pb_rmsnorm(m->w.x, lnf, m->w.norm, h->d_model, PB_EPS_NORM);
    if (!pb_matvec(m, &m->tensors[m->idx_wte], m->w.norm, m->w.logits))
        return false;
    m->position++;
    return true;
}
