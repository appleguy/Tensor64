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
    float scan_base_f[128];
    int32_t Krow[PB_SSM_MAX];
    if (n > PB_SSM_MAX || hd > PB_SSM_MAX)
        return false;
#elif PEBBLE_RSP_SCAN == 2
    if (n > PB_SSM_MAX)
        return false;
#endif
    for (hh = 0; hh < heads; hh++) {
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
         * and returns exact dots.  CPU keeps only the float prep (C/B
         * quantize, K); the per-row update+dot runs on the RSP and the PI
         * pump feeds the weight ring while we wait.  Arithmetic, clamps and
         * rounding are those of the host model below (bit-exact contract is
         * rsplib/test/check_scan_v4.py). */
        static int16_t scan_bq[PB_SCAN_ROWS * 128u] __attribute__((aligned(16)));
        static uint8_t scan_aux[PB_SCAN_AUX_BYTES] __attribute__((aligned(16)));
        static bool scan_aux_ready;
        static float scan_uc;      /* C is shared: quantize it once per layer */
#if PEBBLE_SCAN_VERIFY
        static int32_t verify_st[PB_SCAN_ROWS * 128u];
        static int64_t verify_dot[PB_SCAN_ROWS];
        static uint32_t verify_heads, verify_state_bad, verify_dot_bad;
        static int32_t verify_max_state_diff;
        static uint32_t verify_bq_bad, verify_bq_row, verify_bq_j;
        static int32_t verify_bq_got, verify_bq_ref;
#endif
        float mc = 0.0f, uc;
        int32_t dA15 = (int32_t)((double)dA * 32768.0 + 0.5);
        uint32_t tp;

        if (n != 128u || hd != PB_SCAN_ROWS)
            return false;
        if (dA15 > 32767) {
            dA15 = 32767;
            s_ssm_da_clamp++;
        }
        if (!scan_aux_ready) {
            uint16_t *k = (uint16_t *)(void *)(scan_aux + PB_SCAN_K_OFF);
            static const uint16_t cst[4] = { 0x0001u, 0x4000u, 0x3FFFu, 0xC000u };
            uint32_t ci, cj;
            for (ci = 0; ci < 4u; ci++)
                for (cj = 0; cj < 8u; cj++)
                    k[8u * ci + cj] = cst[ci];
            scan_aux_ready = true;
        }
        {
            int16_t *cq = (int16_t *)(void *)(scan_aux + PB_SCAN_CQ_OFF);
            uint8_t *rc = scan_aux + PB_SCAN_RC_OFF;
            uint8_t *state_head = (uint8_t *)ssm + (size_t)hh * hd * n * 4u;

            tp = TICKS_READ();
            if (hh == 0u) {
                mc = 0.0f;
                for (j = 0; j < n; j++) {
                    float ac = fabsf(C[j]);
                    if (ac > mc) mc = ac;
                }
                scan_uc = mc > 0.0f ? mc / 32767.0f : 1.0f;
                for (j = 0; j < n; j++)
                    cq[j] = pb_ssm_i16((int32_t)lrintf(C[j] / scan_uc));
            }
            uc = scan_uc;
            {
                static float scan_base_f[128];
                uint32_t ts = TICKS_READ();
                float maxB = 0.0f;
                for (j = 0; j < n; j++) {
                    float a = fabsf(B[j]);
                    if (a > maxB) maxB = a;
                }
                if (maxB > 0.0f) {
                    const float imax = 1.0f / maxB;
                    for (j = 0; j < n; j++)
                        scan_base_f[j] = B[j] * imax * 32768.0f;
                } else {
                    for (j = 0; j < n; j++)
                        scan_base_f[j] = 0.0f;
                }
                s_sp_table += TICKS_READ() - ts;
                for (p = 0; p < hd; p++) {
                    float xv = feat[hh * hd + p];
                    float wx = dt * xv;
                    float mb, ub, lam = 0.0f;
                    double ubq = 0.0;
                    int32_t K = 0;
                    int16_t *bqp = scan_bq + (size_t)p * n;
                    uint8_t *r = rc + (size_t)p * 8u;
                    uint32_t tk = TICKS_READ();

                    mb = fabsf(wx) * maxB;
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
                        ubq = (double)K / 34359738368.0;
                        if (ubq > 0.0) {
                            const double lm = (double)mb * 1048576.0 /
                                              (double)K;
                            lam = (float)(wx < 0.0f ? -lm : lm);
                        }
                    }
                    s_sp_k += TICKS_READ() - tk;
                    tk = TICKS_READ();
                    if (ubq > 0.0) {
                        for (j = 0; j < n; j += 4u) {
                            float v0 = scan_base_f[j] * lam;
                            float v1 = scan_base_f[j + 1u] * lam;
                            float v2 = scan_base_f[j + 2u] * lam;
                            float v3 = scan_base_f[j + 3u] * lam;
                            bqp[j] = pb_ssm_i16(scan_round(v0));
                            bqp[j + 1u] = pb_ssm_i16(scan_round(v1));
                            bqp[j + 2u] = pb_ssm_i16(scan_round(v2));
                            bqp[j + 3u] = pb_ssm_i16(scan_round(v3));
                        }
                    } else {
                        for (j = 0; j < n; j++)
                            bqp[j] = 0;
                    }
                    s_sp_q += TICKS_READ() - tk;
                    r[0] = (uint8_t)(dA15 >> 8);
                    r[1] = (uint8_t)dA15;
                    r[2] = 0u;
                    r[3] = 0u;
                    r[4] = (uint8_t)(K >> 24);
                    r[5] = (uint8_t)(K >> 16);
                    r[6] = (uint8_t)(K >> 8);
                    r[7] = (uint8_t)K;
                }
            }
            s_scan_prep_ticks += TICKS_READ() - tp;
#if PEBBLE_SCAN_VERIFY
            if (verify_heads < PEBBLE_SCAN_VERIFY_HEADS) {
                /* Every row's Bq against the reference expression, so a
                 * shared-table slip shows up at its own (row, j). */
                uint32_t vp, vj;
                for (vp = 0; vp < PB_SCAN_ROWS; vp++) {
                    const uint8_t *rr = rc + (size_t)vp * 8u;
                    const int16_t *bc = scan_bq + (size_t)vp * n;
                    int32_t kk = (int32_t)(((uint32_t)rr[4] << 24) |
                                           ((uint32_t)rr[5] << 16) |
                                           ((uint32_t)rr[6] << 8) |
                                           (uint32_t)rr[7]);
                    float wx = dt * feat[hh * hd + vp];
                    double ubq = (double)kk / 34359738368.0;
                    if (ubq <= 0.0)
                        continue;
                    for (vj = 0; vj < 128u; vj++) {
                        int32_t ref = pb_ssm_i16((int32_t)lrintf(
                            (wx * B[vj]) / ubq));
                        if (ref != bc[vj]) {
                            verify_bq_bad++;
                            if (verify_bq_bad == 1u) {
                                verify_bq_row = vp;
                                verify_bq_j = vj;
                                verify_bq_got = bc[vj];
                                verify_bq_ref = ref;
                            }
                        }
                    }
                }
            }
#endif
#if PEBBLE_SCAN_VERIFY
            if (verify_heads < PEBBLE_SCAN_VERIFY_HEADS) {
                /* Ares A/B: the same rc/Bq/Cq/state through the host mode-3
                 * row model, kept for comparison with the RSP result. */
                uint32_t vp, vj;
                for (vp = 0; vp < PB_SCAN_ROWS; vp++) {
                    const uint16_t *lo = (const uint16_t *)(const void *)
                        (state_head + (size_t)vp * 512u);
                    const uint16_t *hi = (const uint16_t *)(const void *)
                        (state_head + (size_t)vp * 512u + 256u);
                    const int16_t *bc = scan_bq + (size_t)vp * n;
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
                        verify_st[vp * 128u + vj] = (int32_t)s64;
                        vdot += s64 * (int64_t)cq[vj];
                    }
                    verify_dot[vp] = vdot;
                }
            }
#endif
            {
                const uint32_t tw = TICKS_READ();
                int fence;
                /* The RSP DMAs state, Bq and aux in and the dots back. The CPU
                 * holds dirty lines for the state (pb_reset zeroed it) and for
                 * scan_aux (Cq/rc), and would read its own stale aux lines
                 * instead of the dots: flush before, invalidate after. */
                uint32_t twb = TICKS_READ();
                data_cache_hit_writeback(state_head, (size_t)hd * n * 4u);
                data_cache_hit_writeback(scan_bq, sizeof scan_bq);
                data_cache_hit_writeback(scan_aux, PB_SCAN_AUX_BYTES);
                s_sp_wb += TICKS_READ() - twb;
                fence = pebble_scan_submit_fenced(state_head, scan_bq,
                                                  scan_aux);
                if (fence <= 0)
                    return false;
                while (!pebble_scan_ready(fence))
                    pb_stream_pump();
                pebble_scan_wait_fence(fence);
                uint32_t tinv = TICKS_READ();
                data_cache_hit_invalidate(state_head, (size_t)hd * n * 4u);
                data_cache_hit_invalidate(scan_aux + PB_SCAN_DOT_OFF,
                                          PB_SCAN_ROWS * 8u);
                s_sp_inv += TICKS_READ() - tinv;
                s_scan_kernel_ticks += TICKS_READ() - tw;
            }
#if PEBBLE_SCAN_VERIFY
            if (verify_heads < PEBBLE_SCAN_VERIFY_HEADS) {
                uint32_t vp, vj;
                for (vp = 0; vp < PB_SCAN_ROWS; vp++) {
                    const uint16_t *lo = (const uint16_t *)(const void *)
                        (state_head + (size_t)vp * 512u);
                    const uint16_t *hi = (const uint16_t *)(const void *)
                        (state_head + (size_t)vp * 512u + 256u);
                    int64_t rsp_dot = ((const int64_t *)(const void *)
                                       (scan_aux + PB_SCAN_DOT_OFF))[vp];
                    if (rsp_dot != verify_dot[vp])
                        verify_dot_bad++;
                    for (vj = 0; vj < 128u; vj++) {
                        int32_t st_rsp = (int32_t)(((uint32_t)hi[vj] << 16) |
                                                   (uint32_t)lo[vj]);
                        int32_t st_cpu = verify_st[vp * 128u + vj];
                        if (st_rsp != st_cpu) {
                            int32_t d = st_rsp - st_cpu;
                            if (d < 0) d = -d;
                            if (d > verify_max_state_diff)
                                verify_max_state_diff = d;
                            verify_state_bad++;
                        }
                    }
                }
                verify_heads++;
                if (verify_heads == PEBBLE_SCAN_VERIFY_HEADS) {
                    debugf("T64BENCH,SCAN_VERIFY,heads=%u,rows=%u,"
                           "state_bad=%u,dot_bad=%u,max_state_diff=%d,"
                           "bq_bad=%u,bq_row=%u,bq_j=%u,bq_got=%d,"
                           "bq_ref=%d\n",
                           (unsigned)verify_heads,
                           (unsigned)(verify_heads * PB_SCAN_ROWS),
                           (unsigned)verify_state_bad,
                           (unsigned)verify_dot_bad,
                           (int)verify_max_state_diff,
                           (unsigned)verify_bq_bad,
                           (unsigned)verify_bq_row,
                           (unsigned)verify_bq_j,
                           (int)verify_bq_got,
                           (int)verify_bq_ref);
                }
            }
#endif
            for (p = 0; p < hd; p++) {
                float xv = feat[hh * hd + p];
                int64_t dot = ((const int64_t *)(const void *)
                               (scan_aux + PB_SCAN_DOT_OFF))[p];
                int32_t dotq = (int32_t)(dot >> 20);
                int32_t ad = dotq < 0 ? -dotq : dotq;
                if (ad > s_ssm_max_dotq)
                    s_ssm_max_dotq = ad;
                y[hh * hd + p] = (float)((double)dot / 1048576.0 *
                                         (double)uc) + dskip[hh] * xv;
            }
        }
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
            float maxB = 0.0f;
            for (j = 0; j < n; j++) {
                float a = fabsf(B[j]);
                if (a > maxB) maxB = a;
            }
            if (maxB > 0.0f) {
                const float imax = 1.0f / maxB;
                for (j = 0; j < n; j++)
                    scan_base_f[j] = B[j] * imax * 32768.0f;
            } else {
                for (j = 0; j < n; j++)
                    scan_base_f[j] = 0.0f;
            }
        }
        for (p = 0; p < hd; p++) {
            float xv = feat[hh * hd + p];
            int32_t *sp = st + ((size_t)hh * hd + p) * n;
            float wx = dt * xv;
            float mb, ub, lam = 0.0f;
            double ubq = 0.0;
            int32_t K = 0;
            int64_t dot = 0;
            int32_t dotq;

            tp = TICKS_READ();
            mb = fabsf(wx) * maxB;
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
                ubq = (double)K / 34359738368.0;
                if (ubq > 0.0) {
                    const double lm = (double)mb * 1048576.0 / (double)K;
                    lam = (float)(wx < 0.0f ? -lm : lm);
                }
            }
            if (ubq > 0.0) {
                for (j = 0; j < n; j += 4u) {
                    float v0 = scan_base_f[j] * lam;
                    float v1 = scan_base_f[j + 1u] * lam;
                    float v2 = scan_base_f[j + 2u] * lam;
                    float v3 = scan_base_f[j + 3u] * lam;
                    Bq[j] = pb_ssm_i16(scan_round(v0));
                    Bq[j + 1u] = pb_ssm_i16(scan_round(v1));
                    Bq[j + 2u] = pb_ssm_i16(scan_round(v2));
                    Bq[j + 3u] = pb_ssm_i16(scan_round(v3));
                }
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
