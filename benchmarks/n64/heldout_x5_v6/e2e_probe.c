/* Per-stage state CRC probe for the e2e decoder (see e2e_probe.h).
 *
 * Every value is serialized big-endian by explicit width, so the host oracle
 * (little-endian) and the N64 (big-endian) hash identical bytes for identical
 * state. Floats are hashed by bit pattern.
 *
 * Lines (all ASCII, one per line, over debugf on device / stderr on host):
 *   P,<prompt>,<pos>,<stage>,<crc6>    stage end
 *   K,<prompt>,<pos>,<crc6>            KV banks, at the S_KVSTORE stage end
 *   M,<prompt>,<pos>,<tag>,<crc6>      Engram sub-step (tag = E_PM_*)
 *   PDONE,<prompt>,<count>             armed step complete
 * Line order is the comparison key; <count> is the number of P/K/M lines
 * emitted in the step.
 */
#include "e2e_probe.h"
#include "e2e_core.h"

#include <stddef.h>
#include <stdint.h>

const void *e_probe_s;
unsigned e_probe_on;
unsigned e_probe_prompt;
unsigned e_engram_off;
static unsigned e_probe_seq;

static inline uint32_t fbits(float v) { union { float f; uint32_t u; } x; x.f = v; return x.u; }

static inline uint32_t crc_u32(uint32_t c, uint32_t v) {
    uint8_t b[4] = {(uint8_t)(v >> 24), (uint8_t)(v >> 16), (uint8_t)(v >> 8), (uint8_t)v};
    return e_crc32(c, b, 4);
}
static inline uint32_t crc_u16(uint32_t c, uint16_t v) {
    uint8_t b[2] = {(uint8_t)(v >> 8), (uint8_t)v};
    return e_crc32(c, b, 2);
}
static inline uint32_t crc_u8(uint32_t c, uint8_t v) { return e_crc32(c, &v, 1); }
static inline uint32_t crc_f32(uint32_t c, float v) { return crc_u32(c, fbits(v)); }

static uint32_t state_crc(const e_state *s) {
    uint32_t c = 0;
    unsigned i;
    for (i = 0; i < E_D; ++i) c = crc_f32(c, s->x[i]);
    for (i = 0; i < E_D; ++i) c = crc_f32(c, s->n[i]);
    for (i = 0; i < E_D; ++i) c = crc_f32(c, s->q[i]);
    for (i = 0; i < 128; ++i) c = crc_f32(c, s->k[i]);
    for (i = 0; i < 128; ++i) c = crc_f32(c, s->v[i]);
    for (i = 0; i < E_D; ++i) c = crc_f32(c, s->a[i]);
    for (i = 0; i < E_D; ++i) c = crc_f32(c, s->o[i]);
    for (i = 0; i < E_F; ++i) c = crc_f32(c, s->gate[i]);
    for (i = 0; i < E_F; ++i) c = crc_f32(c, s->up[i]);
    for (i = 0; i < E_F; ++i) c = crc_f32(c, s->ff[i]);
    for (i = 0; i < E_D; ++i) c = crc_f32(c, s->down[i]);
    for (i = 0; i < E_VOCAB; ++i) c = crc_f32(c, s->logits[i]);
    for (i = 0; i < E_VOCAB; ++i) c = crc_u32(c, (uint32_t)s->q6[i]);
    for (i = 0; i < E_NH * E_HD; ++i) c = crc_u16(c, (uint16_t)s->qcodes[i]);
    for (i = 0; i < E_NH * E_CTX; ++i) c = crc_u16(c, (uint16_t)s->wcodes[i]);
    for (i = 0; i < E_NH; ++i) c = crc_f32(c, s->qscale[i]);
    for (i = 0; i < E_NH; ++i) c = crc_f32(c, s->wscale[i]);
    for (i = 0; i < E_NH * E_CTX; ++i) c = crc_u32(c, (uint32_t)s->kdots[i]);
    for (i = 0; i < E_NH * E_HD; ++i) c = crc_u32(c, (uint32_t)s->vdots[i]);
    for (i = 0; i < E_MAXCOLS; ++i) c = crc_u16(c, (uint16_t)s->quant.act[i]);
    for (i = 0; i < (E_MAXCOLS + 63) / 64; ++i) c = crc_u32(c, (uint32_t)s->quant.sums[i]);
    c = crc_f32(c, s->quant.scale);
    for (i = 0; i < E_D; ++i) c = crc_f32(c, s->engram_mem[i]);
    for (i = 0; i < E_LAYERS; ++i) c = crc_u8(c, s->moe_current[i]);
    for (i = 0; i < E_LAYERS; ++i) c = crc_u8(c, s->moe_next[i]);
    for (i = 0; i < E_LAYERS; ++i) c = crc_f32(c, s->moe_gate[i]);
    for (i = 0; i < E_LAYERS; ++i) c = crc_f32(c, s->moe_gate_next[i]);
    c = crc_u32(c, s->pos);
    return c;
}

/* KV banks live outside the hot buffers; hashed only at the store stage. */
static uint32_t kv_crc(const e_state *s) {
    uint32_t c = 0;
    const uint8_t *kb = (const uint8_t *)s->kc, *vb = (const uint8_t *)s->vc;
    const float *ks = (const float *)s->ks, *vs = (const float *)s->vs;
    size_t n;
    n = sizeof(s->kc);  for (size_t i = 0; i < n; ++i) c = crc_u8(c, kb[i]);
    n = sizeof(s->vc);  for (size_t i = 0; i < n; ++i) c = crc_u8(c, vb[i]);
    n = sizeof(s->ks) / sizeof(float); for (size_t i = 0; i < n; ++i) c = crc_f32(c, ks[i]);
    n = sizeof(s->vs) / sizeof(float); for (size_t i = 0; i < n; ++i) c = crc_f32(c, vs[i]);
    return c;
}

void e_probe_hook(unsigned stage, unsigned begin) {
    const e_state *s = (const e_state *)e_probe_s;
    if (!e_probe_on || !s || begin) return;
    e_probe_emit(e_probe_prompt, s->pos, stage, state_crc(s) & 0xFFFFFFu);
    e_probe_seq++;
    if (stage == S_KVSTORE) {
        e_probe_emit_kv(e_probe_prompt, s->pos, kv_crc(s) & 0xFFFFFFu);
        e_probe_seq++;
    }
}

void e_probe_mark(unsigned tag, const void *state) {
    const e_state *s = (const e_state *)state;
    if (!e_probe_on || !s) return;
    e_probe_emit_mark(e_probe_prompt, s->pos, tag, state_crc(s) & 0xFFFFFFu);
    e_probe_seq++;
}

void e_probe_done(void) { e_probe_emit_done(e_probe_prompt, e_probe_seq); e_probe_seq = 0; }

#ifndef E_PROBE_HOST
#include <libdragon.h>
void e_probe_emit(unsigned prompt, unsigned pos, unsigned stage, uint32_t crc24) {
    debugf("P,%u,%u,%u,%06x\n", prompt, pos, stage, (unsigned)crc24);
}
void e_probe_emit_kv(unsigned prompt, unsigned pos, uint32_t crc24) {
    debugf("K,%u,%u,%06x\n", prompt, pos, (unsigned)crc24);
}
void e_probe_emit_mark(unsigned prompt, unsigned pos, unsigned tag, uint32_t crc24) {
    debugf("M,%u,%u,%u,%06x\n", prompt, pos, tag, (unsigned)crc24);
}
void e_probe_emit_done(unsigned prompt, unsigned seq) {
    debugf("PDONE,%u,%u\n", prompt, seq);
}
#else
#include <stdio.h>
void e_probe_emit(unsigned prompt, unsigned pos, unsigned stage, uint32_t crc24) {
    fprintf(stderr, "P,%u,%u,%u,%06x\n", prompt, pos, stage, (unsigned)crc24);
}
void e_probe_emit_kv(unsigned prompt, unsigned pos, uint32_t crc24) {
    fprintf(stderr, "K,%u,%u,%06x\n", prompt, pos, (unsigned)crc24);
}
void e_probe_emit_mark(unsigned prompt, unsigned pos, unsigned tag, uint32_t crc24) {
    fprintf(stderr, "M,%u,%u,%u,%06x\n", prompt, pos, tag, (unsigned)crc24);
}
void e_probe_emit_done(unsigned prompt, unsigned seq) {
    fprintf(stderr, "PDONE,%u,%u\n", prompt, seq);
}
#endif
