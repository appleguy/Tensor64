"""--flow (needs --beside): the first token's attention and output matrix, one position at a time.

All twelve blocks of the output matrix are asked for before the attention starts and stay in RDRAM until its
end. The RSP multiplies them with one position after the other; behind those twelve jobs the CPU works for the
next two positions: results to floats, input codes, value codes, softmax. The attention's own short RSP
jobs, eight per position, run together between two positions. Every value has the same operations in
the same order as without the option."""
from mixed_direct_build import edit

KERNELS = """
/* The attention in parts, for two positions in work at once (attention_flow.py). */
static _Alignas(16) struct tb_att_result flow_score[4][16][3], flow_value[4][8][3];
static _Alignas(16) int16_t flow_weight[4][3 * 128];
static float flow_scale[4][3];
static bool flow_code(struct tb_pk_sp *sp)
{
    if (sp->failed) return false;
    if (sp->loaded == CODE_ATTENTION) return true;
    const size_t size = (uintptr_t)tb_pk_att_end - (uintptr_t)tb_pk_att_start;
    if (!size || size > 4096 || (size & 7) || ((uintptr_t)tb_pk_att_start & 7) ||
        !transfer(0x1000, tb_pk_att_start, size, false)) return false;
    sp->loaded = CODE_ATTENTION;
    return true;
}
bool tb_pk_flow_scores(struct tb_pk_sp *sp, const struct tb_pk_kv *kv, unsigned live, const int16_t *q)
{
    if (!live || live > 128 || !flow_code(sp)) return false;
    for (unsigned k = 0; k < 4; ++k, q += 3 * 64)
        if (!att_launch(kv, k, live, false, q, flow_score[k])) return false;
    return true;
}
bool tb_pk_flow_values(struct tb_pk_sp *sp, const struct tb_pk_kv *kv, unsigned live)
{
    if (!live || live > kv->live || !flow_code(sp)) return false;
    for (unsigned k = 0; k < 4; ++k)
        if (!att_launch(kv, k, live, true, flow_weight[k], flow_value[k])) return false;
    return true;
}
void tb_pk_flow_weigh(const struct tb_pk_kv *kv, unsigned k, unsigned live, const float *qs, void (*softmax)(float *, int))
{
    att_weigh(kv, k, live, qs, flow_score[k], flow_weight[k], flow_scale[k], softmax);
}
void tb_pk_flow_out(unsigned k, float *out)
{
    for (unsigned h = 0; h < 3; ++h, out += 64)
        for (unsigned j = 0; j < 64; ++j)
            out[j] = (float)att_dot(flow_value[k], h, j) * flow_scale[k][h];
}
/* A quarter of tb_pk_kv_value(); the last one makes the position live. */
bool tb_pk_kv_quarter(struct tb_pk_kv *kv, unsigned k, unsigned pos, const float *value)
{
    if (pos >= 128 || (!k && pos && kv->live != pos)) return false;
    float vs;
    if (!att_scale(value, 127.f, &vs)) return false;
    kv->vs[k][pos] = vs;
    const float vi = vs ? 1.f / vs : 0.f;
    for (unsigned i = 0; i < 8; ++i) {
        for (unsigned j = 0; j < 8; ++j)
            kv->value[k][i][pos][j] = att_code(value[8 * i + j], vi, 127);
        data_cache_hit_writeback(kv->value[k][i][pos & ~1u], 16);
    }
    if (k == 3) kv->live = pos + 1;
    return true;
}
"""

FLOW = """
/* Attention and output matrix of a prompt, position by position (attention_flow.py). */
extern bool tb_pk_flow_scores(struct tb_pk_sp *, const struct tb_pk_kv *, unsigned, const int16_t *);
extern bool tb_pk_flow_values(struct tb_pk_sp *, const struct tb_pk_kv *, unsigned);
extern void tb_pk_flow_weigh(const struct tb_pk_kv *, unsigned, unsigned, const float *, void (*)(float *, int));
extern void tb_pk_flow_out(unsigned, float *);
extern bool tb_pk_kv_quarter(struct tb_pk_kv *, unsigned, unsigned, const float *);
extern const void *jva_peek(unsigned);
extern void tb_ov_flush(void), tb_pk_q4o_reset(void);
enum { FLOW_STEPS = 11 };
static struct { struct tb_pk_kv *kv; int next, after, count; unsigned step; } flow;
/* One short piece for the next position or the one after it; false when both have all they need. */
static bool flow_step(void) {
    if (flow.step < 5 && (flow.next < 0 || flow.next >= flow.count)) flow.step = 5;
    if (flow.step >= 5 && flow.after >= flow.count) flow.step = FLOW_STEPS;
    if (flow.step >= FLOW_STEPS) return false;
    const unsigned s = flow.step++;
    const int t = s < 5 ? flow.next : flow.after;
    struct token_state *state = &tile[t];
    if (s < 2) {
        for (unsigned k = 2 * s; k < 2 * s + 2; ++k) tb_pk_flow_out(k, state->attn.attended + 3 * DIM * k);
    } else if (s < 5) {
        if (!tb_pk_prepare_slab(&projection_input[t], state->attn.attended, s - 2)) kv_failed = true;
    } else if (s < 7) {
        for (unsigned k = 2 * (s - 5); k < 2 * (s - 5) + 2; ++k)
            if (!tb_pk_kv_quarter(flow.kv, k, position + t, state->attn.v + DIM * k)) kv_failed = true;
    } else tb_pk_flow_weigh(flow.kv, s - 7, position + t + 1, q_scale[t] + 3 * (s - 7), softmax);
    return true;
}
static int attention_flow(int layer, int count) {
    enum { BLOCKS = D / 64 };
    const unsigned bytes = tb_pk_band_bytes(TB_PK_Q4, D, 64);
    const void *block[BLOCKS] = {0};
    if (!jva_open(layer, V8_ATTN_O - V8_ATTN_Q, BLOCKS)) return fail("output matrix");
    tb_pk_q4o_reset();
    flow = (__typeof__(flow)){.kv = &kv_rows[layer], .count = count};
    for (int t = -2; t < count; ++t) {
        tb_ov_flush();
        if (t + 1 >= 0 && t + 1 < count && !tb_pk_flow_values(&packed_sp, flow.kv, position + t + 2)) goto fault;
        if (t + 2 < count && !tb_pk_flow_scores(&packed_sp, flow.kv, position + t + 3, (const int16_t *)tile[t + 2].attn.q)) goto fault;
        flow.next = t + 1;
        flow.after = t + 2;
        flow.step = 0;
        for (unsigned b = 0; t >= 0 && b < BLOCKS; ++b) {
            if (!block[b] && !(block[b] = jva_peek(b))) goto fault;
            jip_role = 2u;
            ov_after = LATE(LATE_ADD, t, b, 0);
            if (!tb_pk_project(&packed_sp, &projection_input[t], block[b], bytes, 64, tile[t].attn.q + 64 * b)) goto fault;
            late_run();
            if (flow_step() || tb_pk_q4f_done()) continue;
            if (!chore() && packing.to) pack_some();
        }
        while (flow_step()) {}
        if (kv_failed) goto fault;
    }
    tb_ov_flush();
    late_run();
    if (!tb_pk_drain(&packed_sp)) return fail("packed projection drain");
    tb_pk_q4o_reset();
    for (unsigned b = 0; b < BLOCKS; ++b) {
        if (jva_read(b) != block[b]) goto fault;
        jva_release();
        ++measured.attn;
        measured.attn_jobs += count;
    }
    jva_close();
    ++measured.drains;
    return 0;
fault:
    jva_abort();
    tb_pk_drain(&packed_sp);
    return fail("attention flow");
}
"""


def apply(unit, data):
    if unit.name == "packed_kernels.c":
        # The attention's result buffer and the softmax step get names of their own.
        data = edit(data, "static int32_t att_dot(unsigned h, unsigned i)\n{\n    const struct tb_att_result *r = &att_raw[i / 8][h];",
                    "static int32_t att_dot(struct tb_att_result (*raw)[3], unsigned h, unsigned i)\n{\n"
                    "    const struct tb_att_result *r = &raw[i / 8][h];")
        data = edit(data, "unsigned live, bool av, const int16_t *operand)", "unsigned live, bool av, const int16_t *operand,\n"
                    "                       struct tb_att_result (*raw)[3])")
        data = edit(data, "    data_cache_hit_writeback_invalidate(att_raw, tiles * 96);", "    data_cache_hit_writeback_invalidate(raw, tiles * 96);")
        data = edit(data, "PhysicalAddr(att_raw);", "PhysicalAddr(raw);")
        data = edit(data, "    data_cache_hit_invalidate(att_raw, tiles * 96);", "    data_cache_hit_invalidate(raw, tiles * 96);")
        a = data.index("        for (unsigned h = 0; h < 3; ++h) {\n            const float scale = qs[h] * 0.125f;")
        end = "                weight[t] = 0;\n        }\n"
        b = data.index(end, a) + len(end)
        body = edit(edit(data[a:b], "att_dot(h, t)", "att_dot(raw, h, t)"), "int16_t *weight = att_operand + h * padded;", "int16_t *weight = weights + h * padded;")
        data = data[:a] + "        att_weigh(kv, k, live, qs, att_raw, att_operand, ws, softmax);\n" + data[b:]
        data = edit(data, "    const unsigned padded = (live + 7) & ~7u;\n    for (unsigned k = 0; k < 4; ++k) {\n        float qs[3], ws[3];",
                    "    for (unsigned k = 0; k < 4; ++k) {\n        float qs[3], ws[3];")
        data = edit(data, "live, false, codes))", "live, false, codes, att_raw))")
        data = edit(data, "live, true, att_operand))", "live, true, att_operand, att_raw))")
        data = edit(data, "(float)att_dot(h, j) * ws[h];", "(float)att_dot(att_raw, h, j) * ws[h];")
        a = data.index("bool tb_pk_attend(struct tb_pk_sp *sp, const struct tb_pk_kv *kv, unsigned live,\n", data.index("static bool att_launch("))
        return (data[:a] + "static void att_weigh(const struct tb_pk_kv *kv, unsigned k, unsigned live, const float *qs,\n"
                "                      struct tb_att_result (*raw)[3], int16_t *weights, float *ws, void (*softmax)(float *, int))\n{\n"
                "    const unsigned padded = (live + 7) & ~7u;\n" + body + "}\n" + KERNELS + data[a:])
    if unit.name == "native.c":
        data = edit(data, "static void pa_close(void)\n{\n    pa_on=false;", """
/* Block k of an attention matrix that is held whole, counted from the next to be released. */
const void *jva_peek(unsigned k)
{
    const uint32_t i=vq.released+k;
    if (!pa_on || ov.owed || ve.dead[VQ_AT(i)]) v8c_retain(&controller,243);
    vq_wait(i);
    return vq.pi[VQ_AT(i)].ram;
}
void tb_ov_flush(void) { ov_flush(); }

static void pa_close(void)
{
    pa_on=false;""")
        return data
    if unit.name != "tinybrain.c":
        return data
    data = edit(data, "static int attention_rows(int layer, int count, int first) {", FLOW + "static int attention_rows(int layer, int count, int first) {")
    return edit(data, "    for (int i = 0; i < first; ++i) append_attention(layer, i, 0);\n",
                "    if (kv_failed) return fail(\"packed history\");\n"
                "    if (count > 1 && !first) return attention_flow(layer, count);\n"
                "    for (int i = 0; i < first; ++i) append_attention(layer, i, 0);\n")
