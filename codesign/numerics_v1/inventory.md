# G3 numerics inventory (incomplete)

- Lexical sightings are not runtime op counts; float expressions without lexical markers may be missed; included shared sources are not a complete dependency closure.
- Test, host, dead and conditional code are not distinguished from active guest code.
- Tick graph is incomplete; prices and physical trace linkage are not inferred.

## Source sightings

| File:line | Classes | Code | Count/token | Cost |
|---|---|---|---|---|
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:18 | cast_candidate | `static uint32_t rd32(const uint8_t *p) { return ((uint32_t)p[0] << 24) &#124; ((uint32_t)p[1] << 16) &#124; ((uint32_t)p[2] << 8) &#124; p[3]; }` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:19 | float_sighting | `static float rdf(const uint8_t *p) { uint32_t u = rd32(p); float f; memcpy(&f, &u, 4); return f; }` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:76 | float_sighting | `float *d = f[i].dst;` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:117 | cast_candidate | `for (unsigned d = 0; d < E_HD; d++) sum += (int64_t)k[((t >> 3) * E_HD + d) * 8 + (t & 7)] * qc[h * E_HD + d];` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:119 | cast_candidate | `dots[h * E_CTX + t] = (int32_t)sum;` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:130 | cast_candidate | `for (unsigned t = 0; t < E_CTX; t++) sum += (int64_t)v[t * E_HD + d] * wc[h * E_CTX + t];` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:132 | cast_candidate | `dots[h * E_HD + d] = (int32_t)sum;` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:141 | float_sighting | `float e_expf(float x) {` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:148 | float_sighting | `uint32_t e_crc32_be_floats(const float *x, unsigned n) {` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:153 | cast_candidate | `#define TICK(st, stage, ...) do { uint32_t t0_ = (st)->clock ? (st)->clock() : 0; __VA_ARGS__; if ((st)->clock) (st)->ticks[stage] += (uint32_t)((st)->clock() - t0_); } while (0)` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:155 | float_sighting | `static void rms_norm(const float *x, const float *g, float *y) {` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:159 | float_sighting | `static bool quantize(const float *x, unsigned cols, e_quant *q) {` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:160 | float_sighting | `t64_quant tq = {q->act, q->sums, 0.0f, cols};` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:166 | float_sighting | `static bool gemv_with_quant(e_state *s, const e_backend *be, const e_mat *m, const e_quant *q, float *out) {` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:171 | float_sighting | `float f = q->scale / 64.0f;` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:174 | cast_candidate, float_sighting | `float v0 = (float)s->q6[r + 0] * f;` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:175 | cast_candidate, float_sighting | `float v1 = (float)s->q6[r + 1] * f;` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:176 | cast_candidate, float_sighting | `float v2 = (float)s->q6[r + 2] * f;` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:177 | cast_candidate, float_sighting | `float v3 = (float)s->q6[r + 3] * f;` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:178 | cast_candidate, float_sighting | `float v4 = (float)s->q6[r + 4] * f;` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:179 | cast_candidate, float_sighting | `float v5 = (float)s->q6[r + 5] * f;` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:180 | cast_candidate, float_sighting | `float v6 = (float)s->q6[r + 6] * f;` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:181 | cast_candidate, float_sighting | `float v7 = (float)s->q6[r + 7] * f;` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:191 | cast_candidate, float_sighting | `for (; r < m->rows; r++) out[r] = (float)s->q6[r] * f;` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:196 | float_sighting | `static bool linear(e_state *s, const e_backend *be, const e_mat *m, const float *x, float *out) {` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:204 | float_sighting | `static void rope(const e_model *m, unsigned pos, float *x, unsigned heads) {` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:205 | float_sighting | `t64_rope(x, heads, pos, (const float (*)[32])m->rope_cos, (const float (*)[32])m->rope_sin);` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:210 | float_sighting | `(int8_t *)s->kc[l], (float *)s->ks[l],` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:211 | float_sighting | `(int8_t *)s->vc[l], (float *)s->vs[l])) return false;` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:227 | float_sighting | `float mx = 1e-8f;` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:228 | float_sighting, libm_call | `for (unsigned d = 0; d < E_HD; d++) { float v = s->q[h * 64 + d]; if (!isfinite(v)) ok = false; float a = fabsf(v); if (a > mx) mx = a; }` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:229 | float_sighting | `float qs = mx / 8191.0f; s->qscale[h] = qs;` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:231 | float_sighting, libm_call | `long c = lrintf(s->q[h * 64 + d] / qs);` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:234 | cast_candidate | `s->qcodes[h * 64 + d] = (int16_t)c;` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:244 | float_sighting | `const float *ks = s->ks[l][h / 4], *vs = s->vs[l][h / 4];` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:245 | float_sighting | `float sc[E_CTX], mxs = -3.402823466e+38f;` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:247 | cast_candidate, float_sighting | `float v = (float)s->kdots[h * E_CTX + t] * s->qscale[h];` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:248 | float_sighting | `v = v * ks[t]; v = v * 0.125f;` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:251 | float_sighting | `float sum = 0.0f;` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:253 | float_sighting | `float maxw = 0.0f;` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:254 | float_sighting | `for (unsigned t = 0; t < n; t++) { float w = (sc[t] / sum) * vs[t]; sc[t] = w; if (w > maxw) maxw = w; }` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:255 | float_sighting | `float ws = maxw / 32767.0f;` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:256 | float_sighting | `if (ws < 1e-12f) ws = 1e-12f;` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:260 | float_sighting, libm_call | `if (t < n) { c = lrintf(sc[t] / ws); if (c < 0) c = 0; if (c > 32767) c = 32767; }` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:261 | cast_candidate | `s->wcodes[h * E_CTX + t] = (int16_t)c;` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:270 | cast_candidate, float_sighting | `for (unsigned d = 0; d < E_HD; d++) s->a[h * 64 + d] = (float)s->vdots[h * E_HD + d] * s->wscale[h];` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:306 | float_sighting | `static inline float e_fp16_to_fp32(uint16_t h) {` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:307 | cast_candidate | `uint32_t sign = ((uint32_t)(h & 0x8000U)) << 16;` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:312 | float_sighting | `return 0.0f;` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:315 | float_sighting | `return sign ? -65504.0f : 65504.0f;` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:318 | float_sighting | `float f; memcpy(&f, &u32, sizeof(f));` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:353 | cast_candidate, float_sighting | `float sc = (float)e_scale_q15(&m->emb, token, c / 64) / 32768.0f;` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:354 | cast_candidate, float_sighting | `s->x[c] = (float)e_code(&m->emb, token, c) * sc;` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:368 | float_sighting | `const float *se = m->step_embed[r * 3 + l];` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:371 | float_sighting | `t64_quant tq_attn = {s->quant.act, s->quant.sums, 0.0f, E_D};` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:384 | float_sighting | `t64_quant tq_ffn = {s->quant.act, s->quant.sums, 0.0f, E_D};` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:404 | cast_candidate | `uint16_t sc_u = ((uint16_t)row[64] << 8) &#124; row[65];` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:405 | float_sighting | `float sc = e_fp16_to_fp32(sc_u);` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:407 | cast_candidate, float_sighting | `s->engram_mem[i * 64 + d] = (float)(int8_t)row[d] * sc;` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:412 | float_sighting | `float h_norm_x[E_D], k_norm_k[E_D];` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:415 | float_sighting | `float dot = 0.0f;` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:417 | float_sighting | `float scaled = dot / 22.627416997969522f; /* sqrtf(512.0f) */` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:418 | float_sighting | `float gate = 1.0f / (1.0f + e_expf(-scaled));` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:429 | float_sighting | `t64_quant tq_final = {q->act, q->sums, 0.0f, E_D};` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:436 | float_sighting | `float f_a = q->scale / 64.0f;` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:437 | cast_candidate, float_sighting | `for (unsigned d = 0; d < 128; d++) s->h_mid[d] = (float)s->q6_mid[d] * f_a;` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:447 | float_sighting | `float f = q->scale / 64.0f;` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:454 | cast_candidate, float_sighting | `s->logits[r + 0] = (float)q0 * f;` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:455 | cast_candidate, float_sighting | `s->logits[r + 1] = (float)q1 * f;` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:456 | cast_candidate, float_sighting | `s->logits[r + 2] = (float)q2 * f;` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:457 | cast_candidate, float_sighting | `s->logits[r + 3] = (float)q3 * f;` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:458 | cast_candidate | `if (q0 > best_q) { best_q = q0; best = (int)(r + 0); }` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:459 | cast_candidate | `if (q1 > best_q) { best_q = q1; best = (int)(r + 1); }` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:460 | cast_candidate | `if (q2 > best_q) { best_q = q2; best = (int)(r + 2); }` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:461 | cast_candidate | `if (q3 > best_q) { best_q = q3; best = (int)(r + 3); }` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:468 | float_sighting | `t64_quant tq_final = {q->act, q->sums, 0.0f, E_D};` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:476 | float_sighting | `float f = q->scale / 64.0f;` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:483 | cast_candidate, float_sighting | `s->logits[r + 0] = (float)q0 * f;` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:484 | cast_candidate, float_sighting | `s->logits[r + 1] = (float)q1 * f;` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:485 | cast_candidate, float_sighting | `s->logits[r + 2] = (float)q2 * f;` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:486 | cast_candidate, float_sighting | `s->logits[r + 3] = (float)q3 * f;` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:487 | cast_candidate | `if (q0 > best_q) { best_q = q0; best = (int)(r + 0); }` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:488 | cast_candidate | `if (q1 > best_q) { best_q = q1; best = (int)(r + 1); }` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:489 | cast_candidate | `if (q2 > best_q) { best_q = q2; best = (int)(r + 2); }` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:490 | cast_candidate | `if (q3 > best_q) { best_q = q3; best = (int)(r + 3); }` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.h:36 | float_sighting | `float attn_norm[E_LAYERS][E_D], ffn_norm[E_LAYERS][E_D], final_norm[E_D], step_embed[E_STEPS][E_D];` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.h:37 | float_sighting | `float rope_cos[E_CTX][32], rope_sin[E_CTX][32];` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.h:38 | float_sighting | `float engram_h_norm[E_D], engram_k_norm[E_D];` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.h:43 | float_sighting | `typedef struct { int16_t act[E_MAXCOLS] __attribute__((aligned(16))); int32_t sums[(E_MAXCOLS + 63) / 64]; float scale; } e_quant;` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.h:65 | float_sighting | `float x[E_D], n[E_D], q[E_D], k[128], v[128], a[E_D], o[E_D], gate[E_F], up[E_F], ff[E_F], down[E_D];` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.h:66 | float_sighting | `float logits[E_VOCAB];` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.h:69 | float_sighting | `float qscale[E_NH], wscale[E_NH];` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.h:75 | float_sighting | `float ks[E_LAYERS][2][E_CTX], vs[E_LAYERS][2][E_CTX];` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.h:83 | float_sighting | `float engram_mem[E_D] __attribute__((aligned(16)));` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.h:84 | float_sighting | `float engram_k[E_D] __attribute__((aligned(16)));` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.h:85 | float_sighting | `float engram_v[E_D] __attribute__((aligned(16)));` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.h:86 | float_sighting | `float h_mid[128] __attribute__((aligned(16)));` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.h:100 | float_sighting | `uint32_t e_crc32_be_floats(const float *x, unsigned n);` | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.h:102 | float_sighting | `float e_expf(float x);` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/attention_pipeline.h:37 | float_sighting | `const float *ks=s->ks[l][h/4], *vs=s->vs[l][h/4]; G3SA_B(G3SA_SOFT)` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/attention_pipeline.h:38 | float_sighting | `float sc[E_CTX], mxs=-3.402823466e+38f;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/attention_pipeline.h:40 | cast_candidate, float_sighting | `float v=(float)s->kdots[h*E_CTX+t]*s->qscale[h];` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/attention_pipeline.h:41 | float_sighting | `v=v*ks[t]; v=v*0.125f;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/attention_pipeline.h:44 | float_sighting | `float sum=0.0f;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/attention_pipeline.h:46 | float_sighting | `float maxw=0.0f;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/attention_pipeline.h:47 | float_sighting | `for (unsigned t=0; t<n; t++) { float w=(sc[t]/sum)*vs[t]; sc[t]=w; if (w>maxw) maxw=w; }` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/attention_pipeline.h:48 | float_sighting | `float ws=maxw/32767.0f;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/attention_pipeline.h:49 | float_sighting | `if (ws<1e-12f) ws=1e-12f;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/attention_pipeline.h:53 | float_sighting, libm_call | `if (t<n) { c=lrintf(sc[t]/ws); if (c<0) c=0; if (c>32767) c=32767; }` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/attention_pipeline.h:54 | cast_candidate | `s->wcodes[h*E_CTX+t]=(int16_t)c;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/attention_pipeline.h:72 | cast_candidate | `int64_t sum=(int64_t)s->vdots[h*E_HD+d]+second[d];` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/attention_pipeline.h:74 | cast_candidate | `s->vdots[h*E_HD+d]=(int32_t)sum;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/edge_capture.h:38 | cast_candidate | `if (event==EV_STAGE_BEG) { if (g3_sa_depth<8) g3_sa_stack[g3_sa_depth++]=(uint8_t)(id<G3_SA_OTHER ? id : G3_SA_OTHER); }` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/edge_capture.h:55 | cast_candidate | `#define G3SA_DUMP(t) for (unsigned st=0;st<G3_SA_N;st++) if (g3_sa_ticks[t][st]) debugf("T64EDGE,STAGEACC,index=%u,stage=%u,ticks=%u,rsp_busy_ticks=%u\n",t,st,(unsigned)g3_sa_ticks[t][st],(unsigned)g3_sa_busy[t][st]);` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/edge_capture.h:56 | cast_candidate | `#define G3SA_DUMP_SHAPES() for (unsigned k=0;k<G3_SA_SHAPES;k++) if (g3_sa_shape_ticks[k]) debugf("T64EDGE,SHAPEACC,shape=%d,ticks=%u,rsp_busy_ticks=%u\n",(int)k-1,(unsigned)g3_sa_shape_ticks[k],(unsigned)g3_sa_shape_busy[k]);` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/edge_capture.h:236 | cast_candidate | `g3_edge_append(irq ? &r->irq : &r->main,TICKS_READ(),(uint8_t)event,(uint16_t)id,(uint8_t)detail);` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/edge_capture.h:257 | cast_candidate | `TICKS_READ(),(uint8_t)event,(uint16_t)id,(uint8_t)detail);` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/edge_capture.h:267 | cast_candidate | `uint16_t id=(uint16_t)g3_edge_command_next++;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/edge_capture.h:269 | cast_candidate | `return ((uint32_t)id<<8)&#124;shape;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/edge_capture.h:280 | cast_candidate | `debugf("T64EDGE,CONFIG_FAIL,magic=%08x,mode=%08x,check=%08x\n",(unsigned)config[0],(unsigned)config[1],(unsigned)config[2]);` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/edge_capture.h:296 | cast_candidate | `t,(unsigned)r->main.used,(unsigned)r->irq.used,(unsigned)r->main.lost,(unsigned)r->irq.lost);` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/edge_capture.h:299 | cast_candidate | `t,(unsigned)e.count,(unsigned)e.event,(unsigned)e.id,(unsigned)e.detail,(unsigned)irq);` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/edge_capture.h:306 | cast_candidate | `t,(unsigned)g3_token_chains[t].isr_issued,(unsigned)g3_token_chains[t].poll_issued,` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/edge_capture.h:307 | cast_candidate | `(unsigned)g3_token_chains[t].isr_completed,(unsigned)g3_token_chains[t].poll_completed,` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/edge_capture.h:308 | cast_candidate | `(unsigned)g3_token_chains[t].isr_stale,(unsigned)g3_token_chains[t].max_in_flight);` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/edge_capture.h:309 | cast_candidate | `debugf("T64EDGE,TOKEN,index=%u,start=%u,elapsed=%u\n",t,(unsigned)g3_token_start[t],(unsigned)g3_token_elapsed[t]);` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/edge_capture.h:313 | cast_candidate | `if (e->count) debugf("T64EDGE,TOKEN_EVENT,index=%u,src=%u,event=%u,first=%u,last=%u,count=%u\n",t,s,events[k],(unsigned)e->first,(unsigned)e->last,(unsigned)e->count);` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/edge_capture.h:321 | cast_candidate | `debugf("T64EDGE,GROUP_MATRIX,shape=%u,matrix=%u,layer=%u,path=%u,rows=%u,cols=%u,commands=%u,groups=%u\n",j,(unsigned)s->matrix,(unsigned)s->layer,(unsigned)s->path,(unsigned)s->rows,(unsigned)s->cols,(unsigned)s->commands,(unsigned)s->groups);` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/edge_capture.h:326 | cast_candidate | `g3_edge_timer_on,(unsigned)g3_edges.main.used,(unsigned)g3_edges.irq.used,(unsigned)g3_edges.main.lost,(unsigned)g3_edges.irq.lost);` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/edge_capture.h:328 | cast_candidate | `if (g3_edge_counts[s][e]) debugf("T64EDGE,COUNT,src=%u,event=%u,count=%u\n",s,e,(unsigned)g3_edge_counts[s][e]);` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/edge_capture.h:333 | cast_candidate | `debugf("T64EDGE,TOKEN_BOUNDARY,index=%u,start=%u,elapsed=%u,main=%u,irq=%u,lost_main=%u,lost_irq=%u\n",t,(unsigned)g3_token_event_start[t],(unsigned)g3_token_event_elapsed[t],(unsigned)g3_edges.main.used,(unsigned)g3_edges.irq.used,(unsigned)g3_edges.main.lost,(unsigned)g3_edges.irq.lost);` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/edge_capture.h:335 | cast_candidate | `debugf("T64EDGE,EVENT,tick=%u,event=%u,id=%u,detail=%u,irq=%u\n",(unsigned)e.count,(unsigned)e.event,(unsigned)e.id,(unsigned)e.detail,(unsigned)irq); G3SA_DUMP(t)` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/edge_capture.h:339 | cast_candidate | `debugf("T64EDGE,EVENT,tick=%u,event=%u,id=%u,detail=%u,irq=%u\n",(unsigned)e.count,(unsigned)e.event,(unsigned)e.id,(unsigned)e.detail,(unsigned)irq);` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/edge_ring.h:35 | cast_candidate | `(int32_t)(r->irq.data[*i].count - r->main.data[*m].count) < 0);` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/ffn_overlap.h:15 | float_sighting | `static float g3_expert_scale;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/ffn_overlap.h:32 | float_sighting | `float f=q->scale/64.0f;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/ffn_overlap.h:33 | cast_candidate, float_sighting | `for (unsigned i=0;i<E_F;i++) s->gate[i]=(float)s->q6[i]*f;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/ffn_overlap.h:35 | cast_candidate, float_sighting | `for (unsigned i=0;i<E_F;i++) s->up[i]=(float)s->q6[i]*f;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/ffn_overlap.h:79 | float_sighting | `float f=q->scale/64.0f;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/ffn_overlap.h:83 | float_sighting | `float *dst=k?s->up:s->gate;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/ffn_overlap.h:84 | cast_candidate, float_sighting | `for (unsigned i=0;i<X5V6_MOE_EXPERT;i++) dst[i]=(float)s->q6[i]*f;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/g3_cpu_split.h:31 | cast_candidate | `unsigned w = ((unsigned)codes[0] << 8) &#124; codes[1]; codes += 16;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/g3_cpu_split.h:32 | cast_candidate | `dot += ((int)(w & 15u)-8) * (int32_t)act[j];` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/g3_cpu_split.h:33 | cast_candidate | `dot += ((int)((w >> 4) & 15u)-8) * (int32_t)act[j+1];` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/g3_cpu_split.h:34 | cast_candidate | `dot += ((int)((w >> 8) & 15u)-8) * (int32_t)act[j+2];` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/g3_cpu_split.h:35 | cast_candidate | `dot += ((int)(w >> 12)-8) * (int32_t)act[j+3];` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/g3_cpu_split.h:39 | cast_candidate | `int64_t p = (int64_t)dot * scale;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/g3_cpu_split.h:43 | cast_candidate | `out[row] = (int32_t)total;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/guest_binding.h:11 | cast_candidate | `uint32_t x=((uint32_t)b[0]<<24)&#124;((uint32_t)b[1]<<16)&#124;((uint32_t)b[2]<<8)&#124;b[3];` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/guest_binding.h:59 | float_sighting | `static bool g3_read_input(void *ctx, unsigned token, float *out) {` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/guest_binding.h:146 | cast_candidate | `if ((addr & 15u) &#124;&#124; addr < 0x10000000u &#124;&#124; (uint64_t)addr + size > 0x13fe0000u &#124;&#124;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/guest_binding.h:147 | cast_candidate | `(addr < 0x13900000u && (uint64_t)addr + size > 0x13800000u)) return false;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/guest_binding.h:151 | cast_candidate | `if (head_addr < 0x10000000u &#124;&#124; (uint64_t)head_addr + head_size > 0x13fe0000u &#124;&#124;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/guest_binding.h:152 | cast_candidate | `(head_addr < 0x13900000u && (uint64_t)head_addr + head_size > 0x13800000u)) return false;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/guest_binding.h:165 | float_sighting | `g3_router_native(g3_router_blob); m->g3_router_asset=(const float *)g3_router_blob;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/guest_binding.h:167 | float_sighting | `float tmp[E_D], gates[E_LAYERS]; uint8_t ids[E_LAYERS];` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/guest_binding.h:169 | float_sighting | `m->g3_router_asset,true,1e-6f,tmp,ids,gates)) return false;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/host_asset_check.c:20 | cast_candidate | `return ((uint32_t)p[0] << 24) &#124; ((uint32_t)p[1] << 16) &#124; ((uint32_t)p[2] << 8) &#124; p[3];` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/host_asset_check.c:34 | float_sighting | `float input[512], rank[128], reference_rank[128], logits[16384];` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/host_asset_check.c:36 | cast_candidate, float_sighting | `for (unsigned i = 0; i < 512; ++i) input[i] = ((int)(i * 17 % 97) - 48) / 23.0f;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/host_asset_check.c:37 | float_sighting | `t64_quant tq = {q.act, q.sums, 0.0f, 512};` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/host_asset_check.c:41 | cast_candidate, float_sighting | `for (unsigned i = 0; i < 128; ++i) reference_rank[i] = (float)ref[i] * (refq.scale / 64.0f);` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/host_asset_check.c:42 | float_sighting | `t64_quant rtq = {refq.act, refq.sums, 0.0f, 128};` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/host_asset_check.c:51 | cast_candidate, float_sighting | `if (logits[i] != (float)ref[i] * (refq.scale / 64.0f)) return 0;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/host_asset_check.c:59 | cast_candidate | `for (unsigned i = 0; i < cols; i++) { act[i] = (int16_t)((int)(i * 37 % 127) - 63); sums[i / 64] += act[i]; }` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/host_asset_check.c:60 | float_sighting | `t64_quant q = {act, sums, 1.0f, cols};` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/host_asset_check.c:71 | cast_candidate | `unsigned word = ((unsigned)c[p] << 8) &#124; c[p + 1];` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/host_asset_check.c:72 | cast_candidate | `dot += ((int)((word >> (4 * (col % 4))) & 15) - 8) * act[col];` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/host_asset_check.c:75 | cast_candidate | `int64_t prod = (int64_t)dot * (((unsigned)s[k] << 8) &#124; s[k + 1]);` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/host_asset_check.c:88 | cast_candidate | `if ((uint64_t)co + cs > n &#124;&#124; (uint64_t)so + ss > n &#124;&#124; cs != 16384u * 256u &#124;&#124; ss != 16384u * 2u) return 4;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/host_asset_check.c:92 | float_sighting | `float decoded[G3_INPUT_DIM]; g3_input_decode(row, decoded);` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/host_asset_check.c:97 | cast_candidate, float_sighting | `decoded[col] != (float)code * ((float)scale / 32768.0f)) {` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/host_binding.h:10 | cast_candidate | `uint32_t x=((uint32_t)b[0]<<24)&#124;((uint32_t)b[1]<<16)&#124;((uint32_t)b[2]<<8)&#124;b[3];` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/host_binding.h:16 | float_sighting | `static bool g3_host_row(void *ctx, unsigned token, float *out) {` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/host_binding.h:25 | cast_candidate | `if (!dir &#124;&#124; snprintf(path, sizeof path, "%s/g3_rows.bin", dir) >= (int)sizeof path) return false;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/host_binding.h:28 | cast_candidate | `if (snprintf(path, sizeof path, "%s/z3_head.bin", dir) >= (int)sizeof path) return false;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/host_binding.h:35 | cast_candidate | `if (snprintf(path,sizeof path,"%s/g3_router.bin",dir) >= (int)sizeof path) return false;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/host_binding.h:38 | float_sighting | `g3_router_native(g3_router_blob); m->g3_router_asset=(const float *)g3_router_blob;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/input_row.h:21 | cast_candidate | `return (int)((byte >> (4 * (col & 1))) & 15u) - 8;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/input_row.h:25 | cast_candidate | `return ((unsigned)p[0] << 8) &#124; p[1];` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/input_row.h:27 | float_sighting | `static inline void g3_input_decode(const uint8_t *row, float *out) {` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/input_row.h:29 | cast_candidate, float_sighting | `out[c] = (float)g3_input_code(row, c) * ((float)g3_input_scale(row, c / 64) / 32768.0f);` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/insitu_group_probe.h:26 | cast_candidate | `r.transfers_start=(uint32_t)stream.transfers;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/insitu_group_probe.h:36 | cast_candidate | `r.transfers_end=(uint32_t)stream.transfers;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/rank_head.h:13 | float_sighting | `int32_t *q6, float *rank, float *logits) {` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/rank_head.h:18 | float_sighting | `float f = q->scale / 64.0f;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/rank_head.h:19 | cast_candidate, float_sighting | `for (unsigned i = 0; i < G3_HEAD_RANK; ++i) rank[i] = (float)q6[i] * f;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/rank_head.h:20 | float_sighting | `t64_quant tq = {q->act, q->sums, 0.0f, G3_HEAD_RANK};` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/rank_head.h:24 | float_sighting | `f = q->scale / 64.0f;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/rank_head.h:27 | cast_candidate, float_sighting | `logits[i] = (float)q6[i] * f;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/rank_head.h:28 | cast_candidate | `if (q6[i] > q6[best]) best = (int)i;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/resource_sample.h:21 | cast_candidate | `g3_samples[n]=(g3_sample){tick,(uint8_t)state,(uint8_t)g3_prof_layer,(uint8_t)g3_prof_stage,0};` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/resource_sample.h:35 | cast_candidate | `debugf("T64SAMPLE,TRACE,tick=%u,state=%u,layer=%u,stage=%u\n",(unsigned)e->tick,(unsigned)e->state,(unsigned)e->layer,(unsigned)e->stage);` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/resource_sample.h:57 | cast_candidate | `uintptr_t top = (uintptr_t)0x80000000u + (unsigned)get_memory_size();` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/resource_sample.h:65 | cast_candidate | `(unsigned)(top-g3_paint_initial_sp), (unsigned)(g3_paint_hi-g3_paint_lo),` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/resource_sample.h:66 | cast_candidate | `(unsigned)(top-(first<g3_paint_hi ? first : g3_paint_initial_sp)),` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/resource_sample.h:67 | cast_candidate | `(unsigned)(first<g3_paint_hi));` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_group_trace_capture.h:41 | cast_candidate | `debugf("T64RSPTRACE,CHUNK,index=%u,groups=%u,prefetch=%08x\n",chunks,n,(unsigned)p[24]);` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_group_trace_capture.h:43 | cast_candidate | `debugf("T64RSPTRACE,GROUP,index=%u,start=%08x,end=%08x\n",count,(unsigned)p[i*2],(unsigned)p[i*2+1]);` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_group_trace_capture.h:50 | cast_candidate | `(unsigned)g3_rsp_commands[i].start,(unsigned)g3_rsp_commands[i].end,(unsigned)g3_rsp_commands[i].groups);` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_paired.S:52 | float_sighting | `# Nibble 0 (bits 0..3): $v03 is ready (4 cycles since load)` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_paired.S:58 | float_sighting | `# Nibble 1 (bits 4..7): issue multiply shifts` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_paired.S:70 | float_sighting | `# Nibble 2 (bits 8..11): issue multiply shifts` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_paired.S:82 | float_sighting | `# Nibble 3 (bits 12..15): final multiply shift` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_paired.S:90 | float_sighting | `# Nibble 0 (bits 0..3): $v03 is ready (4 cycles since load)` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_paired.S:96 | float_sighting | `# Nibble 1 (bits 4..7): issue multiply shifts` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_paired.S:108 | float_sighting | `# Nibble 2 (bits 8..11): issue multiply shifts` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_paired.S:120 | float_sighting | `# Nibble 3 (bits 12..15): final multiply shift` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_sched.S:51 | float_sighting | `# Nibble 0 (bits 0..3): $v03 is ready (4 cycles since load)` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_sched.S:57 | float_sighting | `# Nibble 1 (bits 4..7): issue multiply shifts` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_sched.S:69 | float_sighting | `# Nibble 2 (bits 8..11): issue multiply shifts` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_sched.S:81 | float_sighting | `# Nibble 3 (bits 12..15): final multiply shift` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_sched.S:89 | float_sighting | `# Nibble 0 (bits 0..3): $v03 is ready (4 cycles since load)` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_sched.S:95 | float_sighting | `# Nibble 1 (bits 4..7): issue multiply shifts` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_sched.S:107 | float_sighting | `# Nibble 2 (bits 8..11): issue multiply shifts` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_sched.S:119 | float_sighting | `# Nibble 3 (bits 12..15): final multiply shift` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_sched.S:896 | float_sighting, libm_call | `# VMUDL initializes floor(Dlo*r/65536); the three signed mixed` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_sched.S:898 | float_sighting, libm_call | `# Thus ACC=floor(D*S/512), without reconstructing/shifting D*S.` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_split.S:51 | float_sighting | `# Nibble 0 (bits 0..3): $v03 is ready (4 cycles since load)` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_split.S:57 | float_sighting | `# Nibble 1 (bits 4..7): issue multiply shifts` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_split.S:69 | float_sighting | `# Nibble 2 (bits 8..11): issue multiply shifts` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_split.S:81 | float_sighting | `# Nibble 3 (bits 12..15): final multiply shift` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_split.S:89 | float_sighting | `# Nibble 0 (bits 0..3): $v03 is ready (4 cycles since load)` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_split.S:95 | float_sighting | `# Nibble 1 (bits 4..7): issue multiply shifts` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_split.S:107 | float_sighting | `# Nibble 2 (bits 8..11): issue multiply shifts` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_split.S:119 | float_sighting | `# Nibble 3 (bits 12..15): final multiply shift` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_split.S:904 | float_sighting, libm_call | `# VMUDL initializes floor(Dlo*r/65536); the three signed mixed` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_split.S:906 | float_sighting, libm_call | `# Thus ACC=floor(D*S/512), without reconstructing/shifting D*S.` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/runtime_guard.h:13 | cast_candidate | `uintptr_t top = (uintptr_t)0x80000000u + (unsigned)get_memory_size();` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/sd_bank_rows.c:18 | cast_candidate | `if (lba<X5R_BASE_LBA &#124;&#124; lba>X5R_LAST_LBA &#124;&#124; fseek(bank,(long)(lba-X5R_BASE_LBA)*512,SEEK_SET) &#124;&#124;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/stack_paint.h:20 | cast_candidate | `uintptr_t top = (uintptr_t)0x80000000u + (unsigned)get_memory_size();` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/stack_paint.h:28 | cast_candidate | `(unsigned)(top-g3_paint_initial_sp), (unsigned)(g3_paint_hi-g3_paint_lo),` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/stack_paint.h:29 | cast_candidate | `(unsigned)(top-(first<g3_paint_hi ? first : g3_paint_initial_sp)),` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/stack_paint.h:30 | cast_candidate | `(unsigned)(first<g3_paint_hi));` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/t75_sampler.c:13 | cast_candidate | `s->seen[token >> 3] &#124;= (uint8_t)(1u << (token & 7)); return true;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/t75_sampler.c:18 | cast_candidate | `for (size_t i=0; i<count; i++) s->seen[ids[i]>>3] &#124;= (uint8_t)(1u << (ids[i]&7));` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/t75_sampler.c:27 | cast_candidate | `int64_t rank=(int64_t)q[i]*factor;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/test_cpu_split.c:10 | float_sighting | `typedef struct { const int16_t *act; const int32_t *sums; float scale; } e_quant;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/test_cpu_split.c:27 | cast_candidate | `for(unsigned i=0;i<cols;i++) act[i]=(int16_t)(rnd()>>16);` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/test_cpu_split.c:28 | float_sighting | `e_mat m={rows,cols,codes,scales}; e_quant q={act,sums,1.0f}; t64_quant tq={act,sums,1.0f,cols};` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/test_guest_reader.c:10 | float_sighting | `typedef struct { e_mat g3_head_a, g3_head_b; bool (*g3_read_input)(void *, unsigned, float *); void *g3_input_ctx; } e_model;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/test_guest_reader.c:49 | float_sighting | `float out[E_D];` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/test_guest_reader.c:53 | float_sighting | `for (unsigned i = 0; i < E_D; ++i) if (out[i] != 0.5f) return 2;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/test_guest_reader.c:61 | float_sighting | `if (!g3_read_input(NULL,1,out) &#124;&#124; out[0] != 1.0f) return 8;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/test_guest_reader.c:63 | float_sighting | `if (!g3_read_input(NULL,0,out) &#124;&#124; out[0] != 0.5f &#124;&#124; dmas!=prior_dmas &#124;&#124; quiesces!=prior_quiesces) return 9;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/test_guest_reader.c:82 | float_sighting | `if (!g3_read_input(NULL,0,out) &#124;&#124; out[0]!=0.5f &#124;&#124; dmas!=before) return 12;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/test_guest_reader.c:83 | float_sighting | `if (!g3_read_input(NULL,1,out) &#124;&#124; out[0]!=1.0f &#124;&#124; dmas==before) return 13;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/test_sd_jobs.c:55 | cast_candidate | `if (bank) { assert(lba >= X5R_BASE_LBA); assert(fseek(bank, (long)(lba-X5R_BASE_LBA)*512, SEEK_SET)==0); assert(fread(p,512,1,bank)==1); }` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/test_sd_jobs.c:56 | cast_candidate | `else memset(p,(int)(lba&255),512); return 0;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/test_sd_jobs.c:61 | float_sighting | `typedef struct { e_mat g3_head_a,g3_head_b; bool (*g3_read_input)(void *,unsigned,float *); void *g3_input_ctx; } e_model;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/test_sd_jobs.c:73 | cast_candidate | `FILE *f=fopen(path,"rb"); assert(f); assert(fseek(f,(long)idx*34,SEEK_SET)==0);` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/test_sd_jobs.c:85 | cast_candidate | `assert(fseek(bank,(long)(lba-X5R_BASE_LBA)*512,SEEK_SET)==0);` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/test_sd_jobs.c:123 | float_sighting | `float out[512]; g3_rows_rom=0x10000000;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/test_sector_sweep.c:13 | float_sighting | `float vector[LOOKUPS * WIDTH];` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/test_sector_sweep.c:44 | cast_candidate | `sectors[j][i] = (uint8_t)(i * 13u + j * 31u + scale);` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/test_sector_sweep.c:47 | cast_candidate | `row[32] = (uint8_t)(scale >> 8);` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/test_sector_sweep.c:48 | cast_candidate | `row[33] = (uint8_t)scale;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/test_stall_capture.c:18 | cast_candidate | `static void *new_timer(int ticks_, int flags, void (*cb)(int)) { (void)ticks_; (void)flags; (void)cb; return (void *)1; }` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/test_step.c:10 | float_sighting | `static bool row(void *ctx, unsigned token, float *out) {` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/test_step.c:13 | cast_candidate, float_sighting | `for (unsigned i = 0; i < E_D; ++i) out[i] = (float)((int)(i % 17) - 8) / 16.0f;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/test_step.c:18 | float_sighting | `for (unsigned i = 0; i < E_D; ++i) m.final_norm[i] = 1.0f;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/test_two_slot_ring.c:19 | cast_candidate | `owner[slot]=(int64_t)next++; \` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/test_two_slot_ring.c:28 | cast_candidate | `assert(owner[ring_slot(k)] == (int64_t)k);` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/test_visitor_template.c:8 | cast_candidate | `return (unsigned)n;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/tile_epilogue.h:26 | float_sighting | `static bool g3_tile_epilogue(void *ctx, const e_mat *m, const e_quant *q, float *out) {` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/tile_epilogue.h:31 | float_sighting | `float f=q->scale/64.0f;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/tile_epilogue.h:32 | cast_candidate, float_sighting | `for (unsigned i=0;i<m->rows;i++) out[i]=(float)dots[i]*f;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/tile_epilogue.h:48 | float_sighting | `float f=q->scale/64.0f;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/tile_epilogue.h:53 | cast_candidate | `if (w7_expired(start,(uint32_t)TICKS_FROM_MS(W7_RSP_TIMEOUT_MS))) {` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/tile_epilogue.h:61 | cast_candidate, float_sighting | `for (unsigned j=0;j<32;j++) out[tile*32+j]=(float)dots[j]*f;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:11 | float_sighting | `float e_expf(float x); /* deterministic decoder exp, same on host and guest */` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:12 | float_sighting | `static bool g3_trained_route(const float *asset, unsigned d, unsigned layers,` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:13 | float_sighting | `unsigned experts, const float *source, bool initial,` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:14 | float_sighting | `float eps, float *scratch, uint8_t *ids, float *gates) {` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:16 | float_sighting, libm_call | `!experts &#124;&#124; experts > 255 &#124;&#124; !isfinite(eps) &#124;&#124; eps <= 0) return false;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:20 | float_sighting | `float variance=0.0f;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:22 | float_sighting, libm_call | `if (!isfinite(source[i])) return false;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:25 | cast_candidate, float_sighting, libm_call | `float inv=1.0f/sqrtf(variance/(float)d+eps);` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:26 | float_sighting, libm_call | `if (!isfinite(inv)) return false;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:29 | float_sighting | `const float *weights=asset+2*d;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:31 | float_sighting | `float logits[255], best=-INFINITY;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:34 | float_sighting | `float sum=0.0f;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:35 | float_sighting | `const float *w=weights+((size_t)l*experts+e)*d;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:37 | float_sighting, libm_call | `if (!isfinite(sum)) return false;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:44 | float_sighting | `float denom=0.0f;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:46 | float_sighting, libm_call | `if (!isfinite(denom) &#124;&#124; denom<1.0f) return false;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:47 | cast_candidate, float_sighting | `ids[l]=(uint8_t)arg; gates[l]=1.0f/denom;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/visitor_cart_encode.c:15 | cast_candidate | `if (n>=k+1 && !memcmp(s+1,suffix[i],k)) return (unsigned)k+1;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/visitor_cart_encode.c:66 | cast_candidate | `q->node[x].pos=(uint16_t)b; q->node[y].pos=(uint16_t)a;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/visitor_cart_encode.c:74 | cast_candidate | `q->heap[i]=q->heap[q->size]; q->node[q->heap[i]].pos=(uint16_t)i;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/visitor_cart_encode.c:95 | cast_candidate | `unsigned p=q->size++; q->heap[p]=(uint16_t)i; q->node[i].pos=(uint16_t)p;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/visitor_cart_encode.c:105 | cast_candidate | `q.node[i].prev=(uint16_t)(i ? i-1 : NONE);` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/visitor_cart_encode.c:106 | cast_candidate | `q.node[i].next=(uint16_t)(i+1<n ? i+1 : NONE);` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/visitor_cart_encode.c:115 | cast_candidate | `q.node[a].id=id; q.node[a].next=(uint16_t)next;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/visitor_cart_encode.c:116 | cast_candidate | `if (next!=NONE) q.node[next].prev=(uint16_t)a;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/visitor_cart_encode.c:140 | cast_candidate | `unsigned len=superbpe ? super_segment(s+off,(unsigned)n-off) : segment(s+off,(unsigned)n-off), used=len;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/visitor_cart_encode.c:192 | cast_candidate | `count+=got; off=(unsigned)first;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/visitor_cart_encode.c:196 | cast_candidate | `out[count++]=best_id; off+=(unsigned)best_len;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/visitor_cart_pi.c:33 | cast_candidate | `if (!take &#124;&#124; aligned<CART_BASE &#124;&#124; (uint64_t)aligned+dma>CART_END &#124;&#124;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/visitor_cart_pi.c:34 | cast_candidate | `(aligned<USB_END && (uint64_t)aligned+dma>USB_BEGIN)) return 0;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/visitor_cart_pi.c:42 | cast_candidate | `pi_ticks+=(uint32_t)(TICKS_READ()-start); pi_reads++; pi_bytes+=dma;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/visitor_cart_pi.c:45 | cast_candidate | `out+=take; off+=(uint32_t)take; n-=take;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/visitor_cart_pi.c:53 | cast_candidate | `asset_base=alias&0x1fffffffu; asset_size=(uint32_t)size;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/visitor_cart_pi.c:63 | cast_candidate | `if (asset_base<CART_BASE &#124;&#124; (uint64_t)asset_base+asset_size>CART_END &#124;&#124;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/visitor_cart_pi.c:64 | cast_candidate | `(asset_base<USB_END && (uint64_t)asset_base+asset_size>USB_BEGIN)) return 0;` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/visitor_cart_pi.c:68 | cast_candidate | `_Static_assert(sizeof(unsigned)==sizeof(uint32_t),"token ID ABI");` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/visitor_cart_pi.c:81 | cast_candidate | `(unsigned)n,count,(unsigned long long)(pi_ticks-ticks),` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/visitor_cart_pi.c:83 | cast_candidate | `(unsigned)elapsed,(unsigned)TICKS_PER_SECOND);` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/visitor_cart_pi.c:102 | cast_candidate | `id,(unsigned)n,(unsigned long long)(pi_ticks-ticks),` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/visitor_cart_pi.c:104 | cast_candidate | `(unsigned)elapsed,(unsigned)TICKS_PER_SECOND,hex);` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/visitor_cart_reader.c:5 | cast_candidate | `return ((uint32_t)p[0]<<24)&#124;((uint32_t)p[1]<<16)&#124;((uint32_t)p[2]<<8)&#124;p[3];` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/visitor_demo_bridge.c:4 | cast_candidate | `_Static_assert((int)DEMO_PIECE_MAX == (int)VISITOR_PIECE_MAX, "piece ABI mismatch");` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/visitor_stack_paint.h:8 | cast_candidate | `uintptr_t top = (uintptr_t)0x80000000u + (unsigned)get_memory_size();` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/visitor_stack_paint.h:22 | cast_candidate | `uintptr_t top = (uintptr_t)0x80000000u + (unsigned)get_memory_size();` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/visitor_stack_paint.h:30 | cast_candidate | `(unsigned)(top-visitor_paint_sp), (unsigned)(visitor_paint_hi-visitor_paint_lo),` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/visitor_stack_paint.h:31 | cast_candidate | `(unsigned)(top-(first<visitor_paint_hi ? first : visitor_paint_sp)),` | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/visitor_stack_paint.h:32 | cast_candidate | `(unsigned)(first<visitor_paint_hi));` | unknown | UNPRICED |

## Physical stage walls (synthetic, inclusive, overlapping)

Context and capture are identified in JSON; these are not Tick event prices and must not be summed.

| Stage | ms/token | Evidence |
|---|---:|---|
| embed | 95.332 | MEASURED-PHYS inclusive stage wall |
| norm | 34.756 | MEASURED-PHYS inclusive stage wall |
| quant | 38.399 | MEASURED-PHYS inclusive stage wall |
| GEMV | 444.453 | MEASURED-PHYS inclusive stage wall |
| epilogue | 29.381 | MEASURED-PHYS inclusive stage wall |
| RoPE | 8.627 | MEASURED-PHYS inclusive stage wall |
| KV store | 3.007 | MEASURED-PHYS inclusive stage wall |
| attention quant | 13.770 | MEASURED-PHYS inclusive stage wall |
| key | 42.244 | MEASURED-PHYS inclusive stage wall |
| softmax/weight | 126.750 | MEASURED-PHYS inclusive stage wall |
| value | 36.491 | MEASURED-PHYS inclusive stage wall |
| attention finish | 3.463 | MEASURED-PHYS inclusive stage wall |
| activation | 74.333 | MEASURED-PHYS inclusive stage wall |
| rank-head stage | 44.152 | MEASURED-PHYS inclusive stage wall |

## Unpriced Tick operation groups

| Operation | Resources | Events/token in partial graph | Cost |
|---|---|---:|---|
| activation_quant | cpu | 80 | UNPRICED |
| attention_finish | cpu | 20 | UNPRICED |
| cache_invalidate | cpu | 200 | UNPRICED |
| cache_invalidate | cpu | 40 | UNPRICED |
| cache_invalidate | cpu | 1 | UNPRICED |
| cache_invalidate | cpu | 880 | UNPRICED |
| cache_invalidate | cpu | 10 | UNPRICED |
| cache_invalidate | cpu | 103 | UNPRICED |
| cache_writeback | cpu | 160 | UNPRICED |
| cache_writeback | cpu | 40 | UNPRICED |
| cache_writeback | cpu | 80 | UNPRICED |
| cache_writeback | cpu | 206 | UNPRICED |
| cache_writeback_invalidate | cpu | 20 | UNPRICED |
| cache_writeback_invalidate | cpu | 1 | UNPRICED |
| checked_ordered_add | cpu | 160 | UNPRICED |
| counter_init_complete | rsp | 40 | UNPRICED |
| counter_init_issue | cpu | 40 | UNPRICED |
| cpu | cpu | 1 | UNPRICED |
| cpu | cpu | 52 | UNPRICED |
| engram_apply | cpu | 1 | UNPRICED |
| expert_address | cpu | 10 | UNPRICED |
| input_pi | pi | 1 | UNPRICED |
| kv_store | cpu | 10 | UNPRICED |
| logits_conversion | cpu | 1 | UNPRICED |
| norm_quant | cpu | 1 | UNPRICED |
| norm_quant | cpu | 40 | UNPRICED |
| ordered_softmax_quant | cpu | 160 | UNPRICED |
| q6_to_float | cpu | 100 | UNPRICED |
| quantized_input_snapshot | cpu | 20 | UNPRICED |
| residual_add | cpu | 20 | UNPRICED |
| rope | cpu | 20 | UNPRICED |
| route_publish | cpu | 1 | UNPRICED |
| routed_residual_add | cpu | 20 | UNPRICED |
| router_input | cpu | 1 | UNPRICED |
| rsp_command_done | rsp | 40 | UNPRICED |
| rsp_command_opaque | rsp | 640 | UNPRICED |
| rsp_command_opaque | rsp | 40 | UNPRICED |
| rsp_command_opaque | rsp | 103 | UNPRICED |
| rsp_flush | cpu | 160 | UNPRICED |
| rsp_submit | cpu | 320 | UNPRICED |
| rsp_submit | cpu | 40 | UNPRICED |
| rsp_submit | cpu | 40 | UNPRICED |
| rsp_submit | cpu | 103 | UNPRICED |
| rsp_syncpoint_issue | cpu | 180 | UNPRICED |
| rsp_syncpoint_issue | cpu | 20 | UNPRICED |
| rsp_tile_compute | rsp | 880 | UNPRICED |
| runtime_token_end | cpu | 1 | UNPRICED |
| sampler_history | cpu | 1 | UNPRICED |
| sd_usb | pi, sd_usb | 1 | UNPRICED |
| sp_output_dma | sp_dma | 880 | UNPRICED |
| step_embedding | cpu | 20 | UNPRICED |
| tile_counter_publish | rsp | 880 | UNPRICED |
| tile_epilogue | cpu | 880 | UNPRICED |
| trained_router | cpu | 1 | UNPRICED |
| unpack_and_scale | cpu | 40 | UNPRICED |
| unpack_dots | cpu | 480 | UNPRICED |
| unpack_dots | cpu | 103 | UNPRICED |

## Shared decoder: typed host AST operations

Host clang -x c -std=c11 preprocessing; translation unit shown in JSON. Not a staged MIPS build or a dynamic count.

| File:line:column | Function | Expression | Result | Unit | Count/token | Cost |
|---|---|---|---|---|---|---|
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:19:69 | rdf | UnaryOperator `&` | float * | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:19:69 | rdf | UnaryOperator `&` | float * | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:77:47 | e_model_load | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:77:54 | e_model_load | CallExpr `call` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:142:12 | e_expf | CallExpr `call` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:162:5 | quantize | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:170:5 | gemv_with_quant | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:170:5 | gemv_with_quant | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:170:5 | gemv_with_quant | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:170:5 | gemv_with_quant | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:170:5 | gemv_with_quant | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:170:5 | gemv_with_quant | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:170:5 | gemv_with_quant | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:170:5 | gemv_with_quant | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:170:5 | gemv_with_quant | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:170:5 | gemv_with_quant | BinaryOperator `/` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:170:5 | gemv_with_quant | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:170:5 | gemv_with_quant | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:170:5 | gemv_with_quant | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:170:5 | gemv_with_quant | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:170:5 | gemv_with_quant | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:170:5 | gemv_with_quant | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:170:5 | gemv_with_quant | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:170:5 | gemv_with_quant | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:170:5 | gemv_with_quant | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:170:5 | gemv_with_quant | CStyleCastExpr `IntegralToFloating` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:170:5 | gemv_with_quant | CStyleCastExpr `IntegralToFloating` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:170:5 | gemv_with_quant | CStyleCastExpr `IntegralToFloating` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:170:5 | gemv_with_quant | CStyleCastExpr `IntegralToFloating` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:170:5 | gemv_with_quant | CStyleCastExpr `IntegralToFloating` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:170:5 | gemv_with_quant | CStyleCastExpr `IntegralToFloating` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:170:5 | gemv_with_quant | CStyleCastExpr `IntegralToFloating` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:170:5 | gemv_with_quant | CStyleCastExpr `IntegralToFloating` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:170:5 | gemv_with_quant | CStyleCastExpr `IntegralToFloating` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:225:5 | attention | BinaryOperator `/` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:225:5 | attention | BinaryOperator `/` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:225:5 | attention | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:225:5 | attention | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:225:5 | attention | BinaryOperator `>` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:225:5 | attention | CStyleCastExpr `FloatingCast` | double | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:225:5 | attention | CStyleCastExpr `FloatingCast` | long double | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:225:5 | attention | CStyleCastExpr `NoOp` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:225:5 | attention | CallExpr `call` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:225:5 | attention | CallExpr `call` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:225:5 | attention | CallExpr `call` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:225:5 | attention | CallExpr `call` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:225:5 | attention | CallExpr `call` | long | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:242:5 | attention | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:242:5 | attention | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:242:5 | attention | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:242:5 | attention | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:242:5 | attention | BinaryOperator `+` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:242:5 | attention | BinaryOperator `-` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:242:5 | attention | BinaryOperator `/` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:242:5 | attention | BinaryOperator `/` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:242:5 | attention | BinaryOperator `/` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:242:5 | attention | BinaryOperator `<` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:242:5 | attention | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:242:5 | attention | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:242:5 | attention | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:242:5 | attention | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:242:5 | attention | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:242:5 | attention | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:242:5 | attention | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:242:5 | attention | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:242:5 | attention | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:242:5 | attention | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:242:5 | attention | BinaryOperator `>` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:242:5 | attention | BinaryOperator `>` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:242:5 | attention | CStyleCastExpr `IntegralToFloating` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:242:5 | attention | CallExpr `call` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:242:5 | attention | CallExpr `call` | long | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:242:5 | attention | UnaryOperator `-` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:268:5 | attention | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:268:5 | attention | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:268:5 | attention | CStyleCastExpr `IntegralToFloating` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:315:23 | e_fp16_to_fp32 | UnaryOperator `-` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:318:14 | e_fp16_to_fp32 | UnaryOperator `&` | float * | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:318:14 | e_fp16_to_fp32 | UnaryOperator `&` | float * | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:351:5 | e_step | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:351:5 | e_step | BinaryOperator `/` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:351:5 | e_step | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:351:5 | e_step | CStyleCastExpr `IntegralToFloating` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:351:5 | e_step | CStyleCastExpr `IntegralToFloating` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:369:48 | e_step | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:369:58 | e_step | BinaryOperator `+` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:373:13 | e_step | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:383:48 | e_step | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:383:58 | e_step | BinaryOperator `+` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:386:13 | e_step | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:397:17 | e_step | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:397:17 | e_step | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:397:17 | e_step | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:397:17 | e_step | BinaryOperator `+` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:397:17 | e_step | BinaryOperator `/` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:397:17 | e_step | BinaryOperator `/` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:397:17 | e_step | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:397:17 | e_step | CStyleCastExpr `IntegralToFloating` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:397:17 | e_step | CallExpr `call` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:397:17 | e_step | CallExpr `call` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:397:17 | e_step | CompoundAssignOperator `+=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:397:17 | e_step | CompoundAssignOperator `+=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:397:17 | e_step | UnaryOperator `-` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:431:9 | e_step | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:433:9 | e_step | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:433:9 | e_step | BinaryOperator `/` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:433:9 | e_step | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:433:9 | e_step | CStyleCastExpr `IntegralToFloating` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:446:9 | e_step | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:446:9 | e_step | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:446:9 | e_step | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:446:9 | e_step | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:446:9 | e_step | BinaryOperator `/` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:446:9 | e_step | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:446:9 | e_step | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:446:9 | e_step | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:446:9 | e_step | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:446:9 | e_step | CStyleCastExpr `IntegralToFloating` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:446:9 | e_step | CStyleCastExpr `IntegralToFloating` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:446:9 | e_step | CStyleCastExpr `IntegralToFloating` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:446:9 | e_step | CStyleCastExpr `IntegralToFloating` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:470:9 | e_step | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:475:9 | e_step | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:475:9 | e_step | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:475:9 | e_step | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:475:9 | e_step | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:475:9 | e_step | BinaryOperator `/` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:475:9 | e_step | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:475:9 | e_step | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:475:9 | e_step | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:475:9 | e_step | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:475:9 | e_step | CStyleCastExpr `IntegralToFloating` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:475:9 | e_step | CStyleCastExpr `IntegralToFloating` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:475:9 | e_step | CStyleCastExpr `IntegralToFloating` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/e2e_decoder_v1/e2e_core.c:475:9 | e_step | CStyleCastExpr `IntegralToFloating` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/attn_gqa.c:32:18 | t64_attention_gqa | CStyleCastExpr `FloatingCast` | double | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/attn_gqa.c:32:18 | t64_attention_gqa | CStyleCastExpr `FloatingCast` | long double | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/attn_gqa.c:32:18 | t64_attention_gqa | CStyleCastExpr `NoOp` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/attn_gqa.c:32:18 | t64_attention_gqa | CallExpr `call` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/attn_gqa.c:32:18 | t64_attention_gqa | CallExpr `call` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/attn_gqa.c:32:18 | t64_attention_gqa | CallExpr `call` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/attn_gqa.c:33:23 | t64_attention_gqa | CallExpr `call` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/attn_gqa.c:34:17 | t64_attention_gqa | BinaryOperator `>` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/attn_gqa.c:34:25 | t64_attention_gqa | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/attn_gqa.c:36:20 | t64_attention_gqa | BinaryOperator `/` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/attn_gqa.c:37:9 | t64_attention_gqa | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/attn_gqa.c:38:24 | t64_attention_gqa | BinaryOperator `/` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/attn_gqa.c:41:22 | t64_attention_gqa | CallExpr `call` | long | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/attn_gqa.c:41:29 | t64_attention_gqa | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/attn_gqa.c:76:21 | t64_attention_gqa | UnaryOperator `-` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/attn_gqa.c:77:22 | t64_attention_gqa | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/attn_gqa.c:79:23 | t64_attention_gqa | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/attn_gqa.c:79:24 | t64_attention_gqa | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/attn_gqa.c:79:24 | t64_attention_gqa | CStyleCastExpr `IntegralToFloating` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/attn_gqa.c:80:13 | t64_attention_gqa | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/attn_gqa.c:81:17 | t64_attention_gqa | BinaryOperator `>` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/attn_gqa.c:81:26 | t64_attention_gqa | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/attn_gqa.c:87:13 | t64_attention_gqa | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/attn_gqa.c:87:21 | t64_attention_gqa | CallExpr `call` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/attn_gqa.c:87:30 | t64_attention_gqa | BinaryOperator `-` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/attn_gqa.c:88:13 | t64_attention_gqa | CompoundAssignOperator `+=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/attn_gqa.c:92:25 | t64_attention_gqa | BinaryOperator `/` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/attn_gqa.c:95:23 | t64_attention_gqa | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/attn_gqa.c:95:24 | t64_attention_gqa | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/attn_gqa.c:96:13 | t64_attention_gqa | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/attn_gqa.c:97:17 | t64_attention_gqa | BinaryOperator `>` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/attn_gqa.c:97:27 | t64_attention_gqa | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/attn_gqa.c:100:20 | t64_attention_gqa | BinaryOperator `/` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/attn_gqa.c:101:13 | t64_attention_gqa | BinaryOperator `<` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/attn_gqa.c:101:26 | t64_attention_gqa | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/attn_gqa.c:102:9 | t64_attention_gqa | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/attn_gqa.c:103:24 | t64_attention_gqa | BinaryOperator `/` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/attn_gqa.c:109:21 | t64_attention_gqa | CallExpr `call` | long | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/attn_gqa.c:109:28 | t64_attention_gqa | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/attn_gqa.c:132:13 | t64_attention_gqa | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/attn_gqa.c:132:21 | t64_attention_gqa | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/attn_gqa.c:132:21 | t64_attention_gqa | CStyleCastExpr `IntegralToFloating` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/gemv_i4.c:69:25 | t64_q6_epilogue | CStyleCastExpr `FloatingCast` | double | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/gemv_i4.c:69:25 | t64_q6_epilogue | CStyleCastExpr `FloatingCast` | long double | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/gemv_i4.c:69:25 | t64_q6_epilogue | CStyleCastExpr `NoOp` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/gemv_i4.c:69:25 | t64_q6_epilogue | CallExpr `call` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/gemv_i4.c:69:25 | t64_q6_epilogue | CallExpr `call` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/gemv_i4.c:69:25 | t64_q6_epilogue | CallExpr `call` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/gemv_i4.c:69:55 | t64_q6_epilogue | BinaryOperator `<=` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/gemv_i4.c:71:29 | t64_q6_epilogue | BinaryOperator `/` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/gemv_i4.c:72:28 | t64_q6_epilogue | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/gemv_i4.c:72:28 | t64_q6_epilogue | CStyleCastExpr `IntegralToFloating` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/gemv_i4.c:73:10 | t64_q6_epilogue | CStyleCastExpr `FloatingCast` | double | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/gemv_i4.c:73:10 | t64_q6_epilogue | CStyleCastExpr `FloatingCast` | long double | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/gemv_i4.c:73:10 | t64_q6_epilogue | CStyleCastExpr `NoOp` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/gemv_i4.c:73:10 | t64_q6_epilogue | CallExpr `call` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/gemv_i4.c:73:10 | t64_q6_epilogue | CallExpr `call` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/gemv_i4.c:73:10 | t64_q6_epilogue | CallExpr `call` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/gemv_i4.c:74:5 | t64_q6_epilogue | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/gemv_i4.c:74:5 | t64_q6_epilogue | UnaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/gemv_i4.c:74:12 | t64_q6_epilogue | BinaryOperator `==` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/gemv_i4.c:80:17 | t64_gemv_i4_f32 | CStyleCastExpr `FloatingCast` | double | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/gemv_i4.c:80:17 | t64_gemv_i4_f32 | CStyleCastExpr `FloatingCast` | long double | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/gemv_i4.c:80:17 | t64_gemv_i4_f32 | CStyleCastExpr `NoOp` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/gemv_i4.c:80:17 | t64_gemv_i4_f32 | CallExpr `call` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/gemv_i4.c:80:17 | t64_gemv_i4_f32 | CallExpr `call` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/gemv_i4.c:80:17 | t64_gemv_i4_f32 | CallExpr `call` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/gemv_i4.c:80:39 | t64_gemv_i4_f32 | BinaryOperator `<=` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/gemv_i4.c:87:18 | t64_gemv_i4_f32 | CallExpr `call` | bool | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/gemv_i4.c:87:55 | t64_gemv_i4_f32 | UnaryOperator `&` | float * | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/head_argmax.c:21:17 | t64_head_stage_a | CStyleCastExpr `FloatingCast` | double | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/head_argmax.c:21:17 | t64_head_stage_a | CStyleCastExpr `FloatingCast` | long double | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/head_argmax.c:21:17 | t64_head_stage_a | CStyleCastExpr `NoOp` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/head_argmax.c:21:17 | t64_head_stage_a | CallExpr `call` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/head_argmax.c:21:17 | t64_head_stage_a | CallExpr `call` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/head_argmax.c:21:17 | t64_head_stage_a | CallExpr `call` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/head_argmax.c:21:39 | t64_head_stage_a | BinaryOperator `<=` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/head_argmax.c:29:18 | t64_head_stage_a | CallExpr `call` | bool | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/head_argmax.c:29:55 | t64_head_stage_a | UnaryOperator `&` | float * | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/head_argmax.c:44:44 | t64_head_stage_b | CStyleCastExpr `FloatingCast` | double | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/head_argmax.c:44:44 | t64_head_stage_b | CStyleCastExpr `FloatingCast` | long double | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/head_argmax.c:44:44 | t64_head_stage_b | CStyleCastExpr `NoOp` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/head_argmax.c:44:44 | t64_head_stage_b | CallExpr `call` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/head_argmax.c:44:44 | t64_head_stage_b | CallExpr `call` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/head_argmax.c:44:44 | t64_head_stage_b | CallExpr `call` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/head_argmax.c:44:66 | t64_head_stage_b | BinaryOperator `<=` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/head_argmax.c:53:18 | t64_head_stage_b | CallExpr `call` | bool | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/head_argmax.c:53:55 | t64_head_stage_b | UnaryOperator `&` | float * | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/kv_store.c:24:24 | t64_kv_store_ctx | CallExpr `call` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/kv_store.c:25:24 | t64_kv_store_ctx | CallExpr `call` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/kv_store.c:26:17 | t64_kv_store_ctx | BinaryOperator `>` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/kv_store.c:26:26 | t64_kv_store_ctx | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/kv_store.c:27:17 | t64_kv_store_ctx | BinaryOperator `>` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/kv_store.c:27:26 | t64_kv_store_ctx | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/kv_store.c:30:20 | t64_kv_store_ctx | BinaryOperator `/` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/kv_store.c:31:20 | t64_kv_store_ctx | BinaryOperator `/` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/kv_store.c:32:9 | t64_kv_store_ctx | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/kv_store.c:33:9 | t64_kv_store_ctx | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/kv_store.c:35:24 | t64_kv_store_ctx | BinaryOperator `/` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/kv_store.c:36:24 | t64_kv_store_ctx | BinaryOperator `/` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/kv_store.c:45:26 | t64_kv_store_ctx | CallExpr `call` | long | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/kv_store.c:45:33 | t64_kv_store_ctx | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/kv_store.c:46:26 | t64_kv_store_ctx | CallExpr `call` | long | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/kv_store.c:46:33 | t64_kv_store_ctx | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:6:19 | t64_rne_f32_to_i32 | CallExpr `call` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:7:22 | t64_rne_f32_to_i32 | BinaryOperator `-` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:8:20 | t64_rne_f32_to_i32 | CStyleCastExpr `FloatingToIntegral` | int32_t | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:9:9 | t64_rne_f32_to_i32 | BinaryOperator `<` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:10:9 | t64_rne_f32_to_i32 | BinaryOperator `>` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:17:9 | t64_rmsnorm | CompoundAssignOperator `+=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:17:14 | t64_rmsnorm | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:19:17 | t64_rmsnorm | BinaryOperator `/` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:19:24 | t64_rmsnorm | CallExpr `call` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:19:30 | t64_rmsnorm | BinaryOperator `+` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:19:30 | t64_rmsnorm | BinaryOperator `/` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:19:34 | t64_rmsnorm | CStyleCastExpr `IntegralToFloating` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:22:9 | t64_rmsnorm | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:22:22 | t64_rmsnorm | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:22:23 | t64_rmsnorm | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:23:9 | t64_rmsnorm | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:23:22 | t64_rmsnorm | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:23:23 | t64_rmsnorm | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:24:9 | t64_rmsnorm | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:24:22 | t64_rmsnorm | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:24:23 | t64_rmsnorm | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:25:9 | t64_rmsnorm | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:25:22 | t64_rmsnorm | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:25:23 | t64_rmsnorm | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:28:9 | t64_rmsnorm | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:28:18 | t64_rmsnorm | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:28:19 | t64_rmsnorm | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:37:14 | t64_quantize_act | CStyleCastExpr `FloatingCast` | double | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:37:14 | t64_quantize_act | CStyleCastExpr `FloatingCast` | long double | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:37:14 | t64_quantize_act | CStyleCastExpr `NoOp` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:37:14 | t64_quantize_act | CallExpr `call` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:37:14 | t64_quantize_act | CallExpr `call` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:37:14 | t64_quantize_act | CallExpr `call` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:38:19 | t64_quantize_act | CallExpr `call` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:39:13 | t64_quantize_act | BinaryOperator `>` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:39:23 | t64_quantize_act | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:41:28 | t64_quantize_act | BinaryOperator `/` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:42:5 | t64_quantize_act | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:44:30 | t64_quantize_act | BinaryOperator `/` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:52:38 | t64_quantize_act | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:53:33 | t64_quantize_act | CallExpr `call` | int32_t | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:68:9 | t64_norm_quant | CompoundAssignOperator `+=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:68:14 | t64_norm_quant | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:70:17 | t64_norm_quant | BinaryOperator `/` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:70:24 | t64_norm_quant | CallExpr `call` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:70:30 | t64_norm_quant | BinaryOperator `+` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:70:30 | t64_norm_quant | BinaryOperator `/` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:70:34 | t64_norm_quant | CStyleCastExpr `IntegralToFloating` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:75:20 | t64_norm_quant | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:75:21 | t64_norm_quant | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:76:20 | t64_norm_quant | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:77:14 | t64_norm_quant | CStyleCastExpr `FloatingCast` | double | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:77:14 | t64_norm_quant | CStyleCastExpr `FloatingCast` | long double | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:77:14 | t64_norm_quant | CStyleCastExpr `NoOp` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:77:14 | t64_norm_quant | CallExpr `call` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:77:14 | t64_norm_quant | CallExpr `call` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:77:14 | t64_norm_quant | CallExpr `call` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:78:19 | t64_norm_quant | CallExpr `call` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:79:13 | t64_norm_quant | BinaryOperator `>` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:79:23 | t64_norm_quant | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:82:5 | t64_norm_quant | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:82:16 | t64_norm_quant | BinaryOperator `/` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:84:23 | t64_norm_quant | BinaryOperator `/` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:92:50 | t64_norm_quant | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:92:51 | t64_norm_quant | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:93:50 | t64_norm_quant | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:93:51 | t64_norm_quant | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:94:50 | t64_norm_quant | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:94:51 | t64_norm_quant | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:95:50 | t64_norm_quant | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:95:51 | t64_norm_quant | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:96:23 | t64_norm_quant | CallExpr `call` | long | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:96:30 | t64_norm_quant | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:97:23 | t64_norm_quant | CallExpr `call` | long | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:97:30 | t64_norm_quant | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:98:23 | t64_norm_quant | CallExpr `call` | long | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:98:30 | t64_norm_quant | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:99:23 | t64_norm_quant | CallExpr `call` | long | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/norm_quant.c:99:30 | t64_norm_quant | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/rope.c:12:13 | t64_rope | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/rope.c:12:26 | t64_rope | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/rope.c:12:26 | t64_rope | BinaryOperator `-` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/rope.c:12:34 | t64_rope | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/rope.c:13:13 | t64_rope | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/rope.c:13:26 | t64_rope | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/rope.c:13:26 | t64_rope | BinaryOperator `+` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/rope.c:13:34 | t64_rope | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/swiglu.c:9:21 | t64_swiglu | UnaryOperator `-` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/swiglu.c:9:39 | t64_swiglu | UnaryOperator `-` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/swiglu.c:9:57 | t64_swiglu | UnaryOperator `-` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/swiglu.c:9:75 | t64_swiglu | UnaryOperator `-` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/swiglu.c:10:13 | t64_swiglu | BinaryOperator `>` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/swiglu.c:10:26 | t64_swiglu | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/swiglu.c:11:13 | t64_swiglu | BinaryOperator `>` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/swiglu.c:11:26 | t64_swiglu | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/swiglu.c:12:13 | t64_swiglu | BinaryOperator `>` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/swiglu.c:12:26 | t64_swiglu | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/swiglu.c:13:13 | t64_swiglu | BinaryOperator `>` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/swiglu.c:13:26 | t64_swiglu | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/swiglu.c:14:20 | t64_swiglu | CallExpr `call` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/swiglu.c:15:20 | t64_swiglu | CallExpr `call` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/swiglu.c:16:20 | t64_swiglu | CallExpr `call` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/swiglu.c:17:20 | t64_swiglu | CallExpr `call` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/swiglu.c:18:9 | t64_swiglu | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/swiglu.c:18:25 | t64_swiglu | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/swiglu.c:18:26 | t64_swiglu | BinaryOperator `/` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/swiglu.c:18:32 | t64_swiglu | BinaryOperator `+` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/swiglu.c:19:9 | t64_swiglu | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/swiglu.c:19:25 | t64_swiglu | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/swiglu.c:19:26 | t64_swiglu | BinaryOperator `/` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/swiglu.c:19:32 | t64_swiglu | BinaryOperator `+` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/swiglu.c:20:9 | t64_swiglu | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/swiglu.c:20:25 | t64_swiglu | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/swiglu.c:20:26 | t64_swiglu | BinaryOperator `/` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/swiglu.c:20:32 | t64_swiglu | BinaryOperator `+` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/swiglu.c:21:9 | t64_swiglu | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/swiglu.c:21:25 | t64_swiglu | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/swiglu.c:21:26 | t64_swiglu | BinaryOperator `/` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/swiglu.c:21:32 | t64_swiglu | BinaryOperator `+` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/swiglu.c:25:20 | t64_swiglu | UnaryOperator `-` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/swiglu.c:26:13 | t64_swiglu | BinaryOperator `>` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/swiglu.c:26:25 | t64_swiglu | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/swiglu.c:27:19 | t64_swiglu | CallExpr `call` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/swiglu.c:28:9 | t64_swiglu | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/swiglu.c:28:21 | t64_swiglu | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/swiglu.c:28:22 | t64_swiglu | BinaryOperator `/` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/swiglu.c:28:27 | t64_swiglu | BinaryOperator `+` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/swiglu.c:35:9 | t64_vec_add | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/swiglu.c:35:20 | t64_vec_add | BinaryOperator `+` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/swiglu.c:36:9 | t64_vec_add | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/swiglu.c:36:20 | t64_vec_add | BinaryOperator `+` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/swiglu.c:37:9 | t64_vec_add | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/swiglu.c:37:20 | t64_vec_add | BinaryOperator `+` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/swiglu.c:38:9 | t64_vec_add | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/swiglu.c:38:20 | t64_vec_add | BinaryOperator `+` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/swiglu.c:41:9 | t64_vec_add | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/swiglu.c:41:16 | t64_vec_add | BinaryOperator `+` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/t64_kernels.h:117:9 | t64_expf | BinaryOperator `<` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/t64_kernels.h:117:13 | t64_expf | UnaryOperator `-` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/t64_kernels.h:118:9 | t64_expf | BinaryOperator `>` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/t64_kernels.h:118:20 | t64_expf | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/t64_kernels.h:119:15 | t64_expf | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/t64_kernels.h:120:18 | t64_expf | CallExpr `call` | long | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/t64_kernels.h:121:15 | t64_expf | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/t64_kernels.h:121:16 | t64_expf | BinaryOperator `-` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/t64_kernels.h:121:20 | t64_expf | CStyleCastExpr `IntegralToFloating` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/t64_kernels.h:123:5 | t64_expf | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/t64_kernels.h:123:9 | t64_expf | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/t64_kernels.h:123:9 | t64_expf | BinaryOperator `+` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/t64_kernels.h:124:5 | t64_expf | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/t64_kernels.h:124:9 | t64_expf | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/t64_kernels.h:124:9 | t64_expf | BinaryOperator `+` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/t64_kernels.h:125:5 | t64_expf | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/t64_kernels.h:125:9 | t64_expf | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/t64_kernels.h:125:9 | t64_expf | BinaryOperator `+` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/t64_kernels.h:126:5 | t64_expf | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/t64_kernels.h:126:9 | t64_expf | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/t64_kernels.h:126:9 | t64_expf | BinaryOperator `+` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/t64_kernels.h:127:5 | t64_expf | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/t64_kernels.h:127:9 | t64_expf | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/t64_kernels.h:127:9 | t64_expf | BinaryOperator `+` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/t64_kernels.h:128:5 | t64_expf | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/t64_kernels.h:128:9 | t64_expf | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/t64_kernels.h:128:9 | t64_expf | BinaryOperator `+` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/t64_kernels.h:129:5 | t64_expf | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/t64_kernels.h:129:9 | t64_expf | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/t64_kernels.h:129:9 | t64_expf | BinaryOperator `+` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/kernels/t64_kernels.h:133:12 | t64_expf | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/input_row.h:29:9 | g3_input_decode | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/input_row.h:29:18 | g3_input_decode | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/input_row.h:29:18 | g3_input_decode | CStyleCastExpr `IntegralToFloating` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/input_row.h:29:50 | g3_input_decode | BinaryOperator `/` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/input_row.h:29:50 | g3_input_decode | CStyleCastExpr `IntegralToFloating` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:16:39 | g3_trained_route | CStyleCastExpr `FloatingCast` | double | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:16:39 | g3_trained_route | CStyleCastExpr `FloatingCast` | long double | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:16:39 | g3_trained_route | CStyleCastExpr `NoOp` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:16:39 | g3_trained_route | CallExpr `call` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:16:39 | g3_trained_route | CallExpr `call` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:16:39 | g3_trained_route | CallExpr `call` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:16:56 | g3_trained_route | BinaryOperator `<=` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:16:63 | g3_trained_route | ImplicitCastExpr `IntegralToFloating` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:18:38 | g3_trained_route | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:22:18 | g3_trained_route | CStyleCastExpr `FloatingCast` | double | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:22:18 | g3_trained_route | CStyleCastExpr `FloatingCast` | long double | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:22:18 | g3_trained_route | CStyleCastExpr `NoOp` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:22:18 | g3_trained_route | CallExpr `call` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:22:18 | g3_trained_route | CallExpr `call` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:22:18 | g3_trained_route | CallExpr `call` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:23:13 | g3_trained_route | CompoundAssignOperator `+=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:23:25 | g3_trained_route | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:25:19 | g3_trained_route | BinaryOperator `/` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:25:24 | g3_trained_route | CallExpr `call` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:25:30 | g3_trained_route | BinaryOperator `+` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:25:30 | g3_trained_route | BinaryOperator `/` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:25:39 | g3_trained_route | CStyleCastExpr `IntegralToFloating` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:26:14 | g3_trained_route | CStyleCastExpr `FloatingCast` | double | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:26:14 | g3_trained_route | CStyleCastExpr `FloatingCast` | long double | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:26:14 | g3_trained_route | CStyleCastExpr `NoOp` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:26:14 | g3_trained_route | CallExpr `call` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:26:14 | g3_trained_route | CallExpr `call` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:26:14 | g3_trained_route | CallExpr `call` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:27:38 | g3_trained_route | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:27:49 | g3_trained_route | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:27:50 | g3_trained_route | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:31:33 | g3_trained_route | UnaryOperator `-` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:31:34 | g3_trained_route | CallExpr `call` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:36:42 | g3_trained_route | CompoundAssignOperator `+=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:36:49 | g3_trained_route | BinaryOperator `*` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:37:18 | g3_trained_route | CStyleCastExpr `FloatingCast` | double | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:37:18 | g3_trained_route | CStyleCastExpr `FloatingCast` | long double | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:37:18 | g3_trained_route | CStyleCastExpr `NoOp` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:37:18 | g3_trained_route | CallExpr `call` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:37:18 | g3_trained_route | CallExpr `call` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:37:18 | g3_trained_route | CallExpr `call` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:38:13 | g3_trained_route | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:39:17 | g3_trained_route | BinaryOperator `>` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:39:29 | g3_trained_route | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:40:22 | g3_trained_route | BinaryOperator `==` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:45:44 | g3_trained_route | CompoundAssignOperator `+=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:45:53 | g3_trained_route | CallExpr `call` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:45:60 | g3_trained_route | BinaryOperator `-` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:46:14 | g3_trained_route | CStyleCastExpr `FloatingCast` | double | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:46:14 | g3_trained_route | CStyleCastExpr `FloatingCast` | long double | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:46:14 | g3_trained_route | CStyleCastExpr `NoOp` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:46:14 | g3_trained_route | CallExpr `call` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:46:14 | g3_trained_route | CallExpr `call` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:46:14 | g3_trained_route | CallExpr `call` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:46:33 | g3_trained_route | BinaryOperator `<` | int | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:47:30 | g3_trained_route | BinaryOperator `=` | float | UNKNOWN | unknown | UNPRICED |
| benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:47:39 | g3_trained_route | BinaryOperator `/` | float | UNKNOWN | unknown | UNPRICED |

### Standalone host translation units that did not compile

- `benchmarks/n64/g3_champ16k_runtime_v1/attention_pipeline.h`: benchmarks/n64/g3_champ16k_runtime_v1/attention_pipeline.h:5:8: error: unknown type name 'uint16_t'
- `benchmarks/n64/g3_champ16k_runtime_v1/edge_capture.h`: benchmarks/n64/g3_champ16k_runtime_v1/edge_capture.h:3:10: fatal error: 'g3_edge_ring.h' file not found
- `benchmarks/n64/g3_champ16k_runtime_v1/ffn_overlap.h`: benchmarks/n64/g3_champ16k_runtime_v1/ffn_overlap.h:7:25: error: use of undeclared identifier 'e_state'
- `benchmarks/n64/g3_champ16k_runtime_v1/g3_cpu_split.h`: benchmarks/n64/g3_champ16k_runtime_v1/g3_cpu_split.h:3:8: error: unknown type name 'bool'
- `benchmarks/n64/g3_champ16k_runtime_v1/guest_binding.h`: benchmarks/n64/g3_champ16k_runtime_v1/guest_binding.h:2:10: fatal error: 'g3_input_row.h' file not found
- `benchmarks/n64/g3_champ16k_runtime_v1/host_asset_check.c`: benchmarks/n64/g3_champ16k_runtime_v1/host_asset_check.c:3:10: fatal error: 't64_kernels.h' file not found
- `benchmarks/n64/g3_champ16k_runtime_v1/host_binding.h`: benchmarks/n64/g3_champ16k_runtime_v1/host_binding.h:1:10: fatal error: 'g3_input_row.h' file not found
- `benchmarks/n64/g3_champ16k_runtime_v1/insitu_group_probe.h`: benchmarks/n64/g3_champ16k_runtime_v1/insitu_group_probe.h:2:8: error: unknown type name 'bool'
- `benchmarks/n64/g3_champ16k_runtime_v1/rank_head.h`: benchmarks/n64/g3_champ16k_runtime_v1/rank_head.h:6:10: fatal error: 'e2e_core.h' file not found
- `benchmarks/n64/g3_champ16k_runtime_v1/resource_sample.h`: benchmarks/n64/g3_champ16k_runtime_v1/resource_sample.h:4:18: error: unknown type name 'uint32_t'
- `benchmarks/n64/g3_champ16k_runtime_v1/rsp_group_trace_capture.h`: benchmarks/n64/g3_champ16k_runtime_v1/rsp_group_trace_capture.h:5:8: error: unknown type name 'uint32_t'
- `benchmarks/n64/g3_champ16k_runtime_v1/runtime_guard.h`: benchmarks/n64/g3_champ16k_runtime_v1/runtime_guard.h:4:8: error: unknown type name 'uintptr_t'
- `benchmarks/n64/g3_champ16k_runtime_v1/sd_bank_rows.c`: benchmarks/n64/g3_champ16k_runtime_v1/sd_bank_rows.c:6:10: fatal error: 'x5v6_engram_real.h' file not found
- `benchmarks/n64/g3_champ16k_runtime_v1/stack_paint.h`: benchmarks/n64/g3_champ16k_runtime_v1/stack_paint.h:4:8: error: unknown type name 'uintptr_t'
- `benchmarks/n64/g3_champ16k_runtime_v1/tile_epilogue.h`: benchmarks/n64/g3_champ16k_runtime_v1/tile_epilogue.h:26:8: error: unknown type name 'bool'
- `benchmarks/n64/g3_champ16k_runtime_v1/visitor_assets.h`: benchmarks/n64/g3_champ16k_runtime_v1/visitor_assets.h:3:10: fatal error: 'demo.h' file not found
- `benchmarks/n64/g3_champ16k_runtime_v1/visitor_cart_pi.c`: benchmarks/n64/g3_champ16k_runtime_v1/visitor_cart_pi.c:2:10: fatal error: 'libdragon.h' file not found
- `benchmarks/n64/g3_champ16k_runtime_v1/visitor_demo_bridge.c`: benchmarks/n64/g3_champ16k_runtime_v1/visitor_demo_bridge.c:2:10: fatal error: 'demo.h' file not found
- `benchmarks/n64/g3_champ16k_runtime_v1/visitor_keyboard.c`: In file included from benchmarks/n64/g3_champ16k_runtime_v1/visitor_keyboard.c:1:
- `benchmarks/n64/g3_champ16k_runtime_v1/visitor_keyboard.h`: benchmarks/n64/g3_champ16k_runtime_v1/visitor_keyboard.h:4:10: fatal error: 'demo.h' file not found
- `benchmarks/n64/g3_champ16k_runtime_v1/visitor_stack_paint.h`: benchmarks/n64/g3_champ16k_runtime_v1/visitor_stack_paint.h:4:8: error: unknown type name 'uintptr_t'

## RSP assembly source opcodes

Static mnemonic occurrences only: macros, branches and runtime iterations are not expanded; no timing is inferred.

| File | Opcode | Class | Unit | Source occurrences | Count/token |
|---|---|---|---|---:|---|
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_attention_kv_sched.S | addiu | scalar / transfer / pseudo | UNKNOWN | 14 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_attention_kv_sched.S | beqz | scalar / transfer / pseudo | UNKNOWN | 2 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_attention_kv_sched.S | bnez | scalar / transfer / pseudo | UNKNOWN | 3 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_attention_kv_sched.S | ctc2 | scalar / transfer / pseudo | UNKNOWN | 2 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_attention_kv_sched.S | jal | scalar / transfer / pseudo | UNKNOWN | 10 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_attention_kv_sched.S | jr | scalar / transfer / pseudo | UNKNOWN | 2 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_attention_kv_sched.S | li | scalar / transfer / pseudo | UNKNOWN | 28 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_attention_kv_sched.S | lpv | vector memory | UNKNOWN | 80 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_attention_kv_sched.S | lqv | vector memory | UNKNOWN | 14 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_attention_kv_sched.S | move | scalar / transfer / pseudo | UNKNOWN | 34 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_attention_kv_sched.S | sll | scalar / transfer / pseudo | UNKNOWN | 2 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_attention_kv_sched.S | sqv | vector memory | UNKNOWN | 20 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_attention_kv_sched.S | subu | scalar / transfer / pseudo | UNKNOWN | 2 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_attention_kv_sched.S | vadd | vector arithmetic | RSP VU | 4 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_attention_kv_sched.S | vaddc | vector arithmetic | RSP VU | 4 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_attention_kv_sched.S | vmadh | vector arithmetic | RSP VU | 75 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_attention_kv_sched.S | vmudh | vector arithmetic | RSP VU | 5 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_attention_kv_sched.S | vmudm | vector arithmetic | RSP VU | 80 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_attention_kv_sched.S | vsar | vector arithmetic | RSP VU | 10 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_attention_kv_sched.S | vxor | vector arithmetic | RSP VU | 1 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_paired.S | addi | scalar / transfer / pseudo | UNKNOWN | 1 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_paired.S | addiu | scalar / transfer / pseudo | UNKNOWN | 20 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_paired.S | addu | scalar / transfer / pseudo | UNKNOWN | 5 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_paired.S | andi | scalar / transfer / pseudo | UNKNOWN | 2 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_paired.S | b | scalar / transfer / pseudo | UNKNOWN | 1 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_paired.S | beqz | scalar / transfer / pseudo | UNKNOWN | 6 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_paired.S | bne | scalar / transfer / pseudo | UNKNOWN | 3 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_paired.S | bnez | scalar / transfer / pseudo | UNKNOWN | 6 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_paired.S | ctc2 | scalar / transfer / pseudo | UNKNOWN | 3 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_paired.S | jal | scalar / transfer / pseudo | UNKNOWN | 17 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_paired.S | jr | scalar / transfer / pseudo | UNKNOWN | 2 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_paired.S | lhu | scalar / transfer / pseudo | UNKNOWN | 1 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_paired.S | li | scalar / transfer / pseudo | UNKNOWN | 59 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_paired.S | lqv | vector memory | UNKNOWN | 32 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_paired.S | lw | scalar / transfer / pseudo | UNKNOWN | 21 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_paired.S | mfc0 | scalar / transfer / pseudo | UNKNOWN | 2 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_paired.S | move | scalar / transfer / pseudo | UNKNOWN | 47 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_paired.S | mtc2 | scalar / transfer / pseudo | UNKNOWN | 5 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_paired.S | ori | scalar / transfer / pseudo | UNKNOWN | 1 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_paired.S | sll | scalar / transfer / pseudo | UNKNOWN | 9 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_paired.S | sltiu | scalar / transfer / pseudo | UNKNOWN | 1 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_paired.S | sqv | vector memory | UNKNOWN | 18 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_paired.S | sra | scalar / transfer / pseudo | UNKNOWN | 2 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_paired.S | srl | scalar / transfer / pseudo | UNKNOWN | 3 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_paired.S | sw | scalar / transfer / pseudo | UNKNOWN | 11 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_paired.S | vadd | vector arithmetic | RSP VU | 5 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_paired.S | vaddc | vector arithmetic | RSP VU | 4 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_paired.S | vand | vector arithmetic | RSP VU | 24 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_paired.S | vlt | vector arithmetic | RSP VU | 1 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_paired.S | vmacf | vector arithmetic | RSP VU | 1 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_paired.S | vmadh | vector arithmetic | RSP VU | 62 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_paired.S | vmrg | vector arithmetic | RSP VU | 1 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_paired.S | vmudh | vector arithmetic | RSP VU | 4 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_paired.S | vmudl | vector arithmetic | RSP VU | 26 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_paired.S | vmudn | vector arithmetic | RSP VU | 2 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_paired.S | vmulf | vector arithmetic | RSP VU | 1 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_paired.S | vor | vector arithmetic | RSP VU | 4 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_paired.S | vsar | vector arithmetic | RSP VU | 11 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_paired.S | vsub | vector arithmetic | RSP VU | 1 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_paired.S | vsubc | vector arithmetic | RSP VU | 1 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_paired.S | vxor | vector arithmetic | RSP VU | 3 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_sched.S | addi | scalar / transfer / pseudo | UNKNOWN | 1 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_sched.S | addiu | scalar / transfer / pseudo | UNKNOWN | 25 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_sched.S | addu | scalar / transfer / pseudo | UNKNOWN | 5 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_sched.S | andi | scalar / transfer / pseudo | UNKNOWN | 3 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_sched.S | b | scalar / transfer / pseudo | UNKNOWN | 1 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_sched.S | beqz | scalar / transfer / pseudo | UNKNOWN | 6 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_sched.S | bne | scalar / transfer / pseudo | UNKNOWN | 3 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_sched.S | bnez | scalar / transfer / pseudo | UNKNOWN | 7 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_sched.S | ctc2 | scalar / transfer / pseudo | UNKNOWN | 3 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_sched.S | jal | scalar / transfer / pseudo | UNKNOWN | 17 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_sched.S | jr | scalar / transfer / pseudo | UNKNOWN | 2 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_sched.S | lhu | scalar / transfer / pseudo | UNKNOWN | 3 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_sched.S | li | scalar / transfer / pseudo | UNKNOWN | 59 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_sched.S | lqv | vector memory | UNKNOWN | 53 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_sched.S | lw | scalar / transfer / pseudo | UNKNOWN | 21 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_sched.S | mfc0 | scalar / transfer / pseudo | UNKNOWN | 2 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_sched.S | move | scalar / transfer / pseudo | UNKNOWN | 46 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_sched.S | mtc2 | scalar / transfer / pseudo | UNKNOWN | 7 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_sched.S | ori | scalar / transfer / pseudo | UNKNOWN | 1 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_sched.S | sll | scalar / transfer / pseudo | UNKNOWN | 10 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_sched.S | sltiu | scalar / transfer / pseudo | UNKNOWN | 1 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_sched.S | sqv | vector memory | UNKNOWN | 20 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_sched.S | sra | scalar / transfer / pseudo | UNKNOWN | 2 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_sched.S | srl | scalar / transfer / pseudo | UNKNOWN | 4 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_sched.S | sw | scalar / transfer / pseudo | UNKNOWN | 11 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_sched.S | vadd | vector arithmetic | RSP VU | 9 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_sched.S | vaddc | vector arithmetic | RSP VU | 8 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_sched.S | vand | vector arithmetic | RSP VU | 24 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_sched.S | vlt | vector arithmetic | RSP VU | 1 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_sched.S | vmacf | vector arithmetic | RSP VU | 1 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_sched.S | vmadh | vector arithmetic | RSP VU | 123 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_sched.S | vmadm | vector arithmetic | RSP VU | 1 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_sched.S | vmadn | vector arithmetic | RSP VU | 1 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_sched.S | vmrg | vector arithmetic | RSP VU | 1 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_sched.S | vmudh | vector arithmetic | RSP VU | 8 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_sched.S | vmudl | vector arithmetic | RSP VU | 27 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_sched.S | vmudn | vector arithmetic | RSP VU | 2 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_sched.S | vmulf | vector arithmetic | RSP VU | 1 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_sched.S | vor | vector arithmetic | RSP VU | 4 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_sched.S | vsar | vector arithmetic | RSP VU | 21 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_sched.S | vsub | vector arithmetic | RSP VU | 2 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_sched.S | vsubc | vector arithmetic | RSP VU | 2 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_sched.S | vxor | vector arithmetic | RSP VU | 3 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_split.S | addi | scalar / transfer / pseudo | UNKNOWN | 1 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_split.S | addiu | scalar / transfer / pseudo | UNKNOWN | 25 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_split.S | addu | scalar / transfer / pseudo | UNKNOWN | 5 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_split.S | andi | scalar / transfer / pseudo | UNKNOWN | 4 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_split.S | b | scalar / transfer / pseudo | UNKNOWN | 1 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_split.S | beqz | scalar / transfer / pseudo | UNKNOWN | 6 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_split.S | bne | scalar / transfer / pseudo | UNKNOWN | 3 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_split.S | bnez | scalar / transfer / pseudo | UNKNOWN | 8 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_split.S | ctc2 | scalar / transfer / pseudo | UNKNOWN | 3 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_split.S | jal | scalar / transfer / pseudo | UNKNOWN | 17 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_split.S | jr | scalar / transfer / pseudo | UNKNOWN | 2 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_split.S | lhu | scalar / transfer / pseudo | UNKNOWN | 3 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_split.S | li | scalar / transfer / pseudo | UNKNOWN | 59 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_split.S | lqv | vector memory | UNKNOWN | 53 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_split.S | lw | scalar / transfer / pseudo | UNKNOWN | 21 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_split.S | mfc0 | scalar / transfer / pseudo | UNKNOWN | 2 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_split.S | move | scalar / transfer / pseudo | UNKNOWN | 47 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_split.S | mtc2 | scalar / transfer / pseudo | UNKNOWN | 7 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_split.S | ori | scalar / transfer / pseudo | UNKNOWN | 1 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_split.S | sll | scalar / transfer / pseudo | UNKNOWN | 10 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_split.S | sltiu | scalar / transfer / pseudo | UNKNOWN | 1 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_split.S | sqv | vector memory | UNKNOWN | 20 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_split.S | sra | scalar / transfer / pseudo | UNKNOWN | 2 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_split.S | srl | scalar / transfer / pseudo | UNKNOWN | 5 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_split.S | sw | scalar / transfer / pseudo | UNKNOWN | 11 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_split.S | vadd | vector arithmetic | RSP VU | 9 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_split.S | vaddc | vector arithmetic | RSP VU | 8 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_split.S | vand | vector arithmetic | RSP VU | 24 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_split.S | vlt | vector arithmetic | RSP VU | 1 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_split.S | vmacf | vector arithmetic | RSP VU | 1 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_split.S | vmadh | vector arithmetic | RSP VU | 123 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_split.S | vmadm | vector arithmetic | RSP VU | 1 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_split.S | vmadn | vector arithmetic | RSP VU | 1 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_split.S | vmrg | vector arithmetic | RSP VU | 1 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_split.S | vmudh | vector arithmetic | RSP VU | 8 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_split.S | vmudl | vector arithmetic | RSP VU | 27 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_split.S | vmudn | vector arithmetic | RSP VU | 2 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_split.S | vmulf | vector arithmetic | RSP VU | 1 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_split.S | vor | vector arithmetic | RSP VU | 4 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_split.S | vsar | vector arithmetic | RSP VU | 21 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_split.S | vsub | vector arithmetic | RSP VU | 2 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_split.S | vsubc | vector arithmetic | RSP VU | 2 | unknown |
| benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_split.S | vxor | vector arithmetic | RSP VU | 3 | unknown |

## Partial Tick event inventory (not exclusive wall time)

8975 events, 21 conditional service predictions; no total latency or time coverage is implied.

| Operation | Unit | Format | Operand location | Events/token | Priced | Predicted CP0 ticks |
|---|---|---|---|---:|---:|---:|
| activation_quant | VR4300 FPU and integer | f32 -> s16 codes, s32 sums | CPU activation buffers; cache state unknown | 80 | 0 | UNPRICED |
| attention_finish | VR4300 (integer/FPU unresolved) | UNKNOWN | UNKNOWN | 20 | 0 | UNPRICED |
| cache_invalidate | VR4300 cache management | not applicable | CPU cache / RDRAM | 200 | 0 | UNPRICED |
| cache_invalidate | VR4300 cache management | not applicable | CPU cache / RDRAM | 40 | 0 | UNPRICED |
| cache_invalidate | VR4300 cache management | not applicable | CPU cache / RDRAM | 1 | 0 | UNPRICED |
| cache_invalidate | VR4300 cache management | not applicable | CPU cache / RDRAM | 880 | 0 | UNPRICED |
| cache_invalidate | VR4300 cache management | not applicable | CPU cache / RDRAM | 10 | 0 | UNPRICED |
| cache_invalidate | VR4300 cache management | not applicable | CPU cache / RDRAM | 103 | 0 | UNPRICED |
| cache_writeback | VR4300 cache management | not applicable | CPU cache -> RDRAM | 160 | 0 | UNPRICED |
| cache_writeback | VR4300 cache management | not applicable | CPU cache -> RDRAM | 40 | 0 | UNPRICED |
| cache_writeback | VR4300 cache management | not applicable | CPU cache -> RDRAM | 80 | 0 | UNPRICED |
| cache_writeback | VR4300 cache management | not applicable | CPU cache -> RDRAM | 206 | 0 | UNPRICED |
| cache_writeback_invalidate | VR4300 cache management | not applicable | CPU cache / RDRAM | 20 | 0 | UNPRICED |
| cache_writeback_invalidate | VR4300 cache management | not applicable | CPU cache / RDRAM | 1 | 0 | UNPRICED |
| checked_ordered_add | VR4300 integer | s32 + s32 via s64 -> s32 | CPU dot buffers; cache state unknown | 160 | 0 | UNPRICED |
| counter_init_complete | RSP (SU/VU unresolved) | counter | DMEM saved state | 40 | 0 | UNPRICED |
| counter_init_issue | VR4300 integer | command words | command queue; cache state unknown | 40 | 0 | UNPRICED |
| cpu | VR4300 (integer/FPU unresolved) | UNKNOWN | UNKNOWN | 1 | 0 | UNPRICED |
| cpu | VR4300 (integer/FPU unresolved) | UNKNOWN | UNKNOWN | 52 | 0 | UNPRICED |
| engram_apply | VR4300 (integer/FPU unresolved) | UNKNOWN | UNKNOWN | 1 | 0 | UNPRICED |
| expert_address | VR4300 (integer/FPU unresolved) | UNKNOWN | UNKNOWN | 10 | 0 | UNPRICED |
| external_input | dependency fence (no service) | UNKNOWN | UNKNOWN | 1 | 0 | UNPRICED |
| external_input | dependency fence (no service) | UNKNOWN | UNKNOWN | 1 | 0 | UNPRICED |
| external_input | dependency fence (no service) | UNKNOWN | UNKNOWN | 1 | 0 | UNPRICED |
| fence | dependency fence (no service) | UNKNOWN | UNKNOWN | 80 | 0 | UNPRICED |
| fence | dependency fence (no service) | UNKNOWN | UNKNOWN | 206 | 0 | UNPRICED |
| fence | dependency fence (no service) | UNKNOWN | UNKNOWN | 22 | 0 | UNPRICED |
| input_pi | PI DMA | UNKNOWN | UNKNOWN | 1 | 0 | UNPRICED |
| kv_store | VR4300 (integer/FPU unresolved) | UNKNOWN | UNKNOWN | 10 | 0 | UNPRICED |
| logits_conversion | VR4300 FPU and integer | s32 Q6 -> f32; s32 argmax | CPU logits buffer; cache state unknown | 1 | 0 | UNPRICED |
| norm_quant | VR4300 FPU and integer | f32 -> s16 codes, s32 sums | CPU activation buffers; cache state unknown | 1 | 0 | UNPRICED |
| norm_quant | VR4300 FPU and integer | f32 -> s16 codes, s32 sums | CPU activation buffers; cache state unknown | 40 | 0 | UNPRICED |
| ordered_softmax_quant | VR4300 FPU and integer | f32 -> s16 | CPU weights buffer; cache state unknown | 160 | 0 | UNPRICED |
| pi_weight | PI DMA | packed weights; exact format varies | cart SDRAM -> RDRAM | 20 | 20 | 33196740 |
| q6_to_float | VR4300 FPU and integer | s32 Q6 -> f32 | CPU buffers; cache state unknown | 100 | 0 | UNPRICED |
| quantized_input_snapshot | VR4300 (integer/FPU unresolved) | UNKNOWN | UNKNOWN | 20 | 0 | UNPRICED |
| residual_add | VR4300 (integer/FPU unresolved) | UNKNOWN | UNKNOWN | 20 | 0 | UNPRICED |
| ring_fence | dependency fence (no service) | UNKNOWN | UNKNOWN | 50 | 0 | UNPRICED |
| rope | VR4300 (integer/FPU unresolved) | UNKNOWN | UNKNOWN | 20 | 0 | UNPRICED |
| route_publish | VR4300 (integer/FPU unresolved) | UNKNOWN | UNKNOWN | 1 | 0 | UNPRICED |
| routed_residual_add | VR4300 (integer/FPU unresolved) | UNKNOWN | UNKNOWN | 20 | 0 | UNPRICED |
| router_input | VR4300 (integer/FPU unresolved) | UNKNOWN | UNKNOWN | 1 | 0 | UNPRICED |
| rsp_command_done | RSP (SU/VU unresolved) | UNKNOWN | UNKNOWN | 40 | 0 | UNPRICED |
| rsp_command_opaque | RSP (SU/VU unresolved) | UNKNOWN | UNKNOWN | 640 | 0 | UNPRICED |
| rsp_command_opaque | RSP (SU/VU unresolved) | UNKNOWN | UNKNOWN | 40 | 0 | UNPRICED |
| rsp_command_opaque | RSP (SU/VU unresolved) | UNKNOWN | UNKNOWN | 103 | 0 | UNPRICED |
| rsp_flush | VR4300 (integer/FPU unresolved) | UNKNOWN | UNKNOWN | 160 | 0 | UNPRICED |
| rsp_submit | VR4300 integer | command words | command queue; cache state unknown | 320 | 0 | UNPRICED |
| rsp_submit | VR4300 integer | command words | command queue; cache state unknown | 40 | 0 | UNPRICED |
| rsp_submit | VR4300 integer | command words | command queue; cache state unknown | 40 | 0 | UNPRICED |
| rsp_submit | VR4300 integer | command words | command queue; cache state unknown | 103 | 0 | UNPRICED |
| rsp_syncpoint_issue | VR4300 integer | synchronization | command queue; cache state unknown | 180 | 0 | UNPRICED |
| rsp_syncpoint_issue | VR4300 integer | synchronization | command queue; cache state unknown | 20 | 0 | UNPRICED |
| rsp_syncpoint_wait | UNKNOWN | synchronization | syncpoint; cache state unknown | 180 | 0 | UNPRICED |
| rsp_syncpoint_wait | UNKNOWN | synchronization | syncpoint; cache state unknown | 20 | 0 | UNPRICED |
| rsp_tile_compute | RSP (SU/VU unresolved) | UNKNOWN | UNKNOWN | 880 | 0 | UNPRICED |
| runtime_token_end | VR4300 (integer/FPU unresolved) | UNKNOWN | UNKNOWN | 1 | 0 | UNPRICED |
| sampler | VR4300 integer | s32 logits, s64 ranking | CPU logits and seen bitmap; cache state unknown | 1 | 1 | 299951 |
| sampler_history | VR4300 integer | u8 bitset | CPU history bitmap; cache state unknown | 1 | 0 | UNPRICED |
| sd_usb | UNKNOWN | UNKNOWN | UNKNOWN | 1 | 0 | UNPRICED |
| sp_output_dma | SP DMA | s32 Q6 | DMEM -> RDRAM | 880 | 0 | UNPRICED |
| step_embedding | VR4300 (integer/FPU unresolved) | UNKNOWN | UNKNOWN | 20 | 0 | UNPRICED |
| tile_counter_publish | RSP (SU/VU unresolved) | counter | DMEM saved state | 880 | 0 | UNPRICED |
| tile_epilogue | VR4300 FPU and integer | s32 Q6 -> f32 | RDRAM raw buffer; cache state after invalidate not modeled | 880 | 0 | UNPRICED |
| trained_router | VR4300 FPU and integer | f32 logits and gate; u8 route ids | CPU router assets, scratch and outputs; cache state unknown | 1 | 0 | UNPRICED |
| unpack_and_scale | VR4300 FPU and integer | planar u16 halves -> s32 Q6 -> f32 | CPU raw and dot buffers; cache state unknown | 40 | 0 | UNPRICED |
| unpack_dots | VR4300 integer | planar u16 halves -> s32 | CPU raw and dot buffers; cache state unknown | 480 | 0 | UNPRICED |
| unpack_dots | VR4300 integer | planar u16 halves -> s32 | CPU raw and dot buffers; cache state unknown | 103 | 0 | UNPRICED |
