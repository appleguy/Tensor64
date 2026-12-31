"""--flow (needs --beside): the first token's attention and output matrix, one position at a time.

All twelve blocks of the output matrix are asked for before the attention starts and stay in RDRAM until its
end. The RSP multiplies them with one position after the other; behind those twelve jobs the CPU works for the
next two positions: results to floats, input codes, value codes, softmax. The attention's own short RSP
jobs, eight per position, run together between two positions. Every value has the same operations in
the same order as without the option."""
import re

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


EXPERTS = """
extern unsigned vs_guesses(unsigned, unsigned char *);
/* What the bound plan runs, without building and checking it: live experts in the plan's order, their
 * sixteen blocks in the fixed order, the positions that chose them in order. The queue's wrapper gets the
 * experts and their number of positions, which is all it reads from a plan. */
enum v8x_result tb_experts_run(const struct v8x_plan *p, const struct v8x_grant *g, const struct v8x_callbacks *cb, void *ctx) {
    static struct v8x_op ops[V8X_BANDS];
    for (unsigned n = 0; n < p->count; ++n) {
        const unsigned e = p->batches[n].expert;
        struct v8x_consumer who[TILE];
        struct v8x_batch batch = {.consumers = who, .ops = ops, .expert = (uint8_t)e};
        for (unsigned t = 0; t < p->positions; ++t)
            for (unsigned r = 0; r < SELECTED; ++r)
                if (tile[t].ffn.ids[r] == (int)e) {
                    who[batch.count++] = (struct v8x_consumer){position + t, (uint8_t)t, (uint8_t)r};
                    break;
                }
        if (batch.count != p->batches[n].count) return V8X_ROUTE;
        for (unsigned j = 0; j < V8X_BANDS; ++j) {
            const unsigned k = exec_order.band[j];
            struct v8x_op *op = ops + j;
            struct v8_band b;
            const void *payload = NULL;
            if (v8_lookup(p->layer, k < 8 ? V8_GATE : V8_UP, e, k % 8 * 64, &b)) return V8X_EXTENT;
            op->image_offset = b.sector * 512u;
            op->valid_bytes = b.valid_bytes;
            op->backing_bytes = b.padded_bytes;
            op->row_start = (uint16_t)(k % 8 * 64);
            op->role = k < 8 ? V8A_GATE : V8A_UP;
            if (!cb->read(ctx, &batch, op, &payload) || payload != g->ram[0].addr) return V8X_READ;
            for (unsigned i = 0; i < batch.count; ++i)
                if (!cb->project(ctx, &batch, op, i, payload)) return V8X_PROJECT;
            if (!cb->release(ctx, op)) return V8X_RELEASE;
        }
        if (!cb->drain(ctx, &batch)) return V8X_DRAIN;
        if (!cb->down(ctx, &batch)) return V8X_DOWN;
    }
    return V8X_OK;
}

"""


def direct_experts(unit, data):
    """--direct-experts: tinybrain.c runs the experts without the general plan."""
    if unit.name == "native.c":
        return edit(edit(data, "=__real_v8x_execute(p,live,&matched,&wrapped,ctx);", "=tb_experts_run(p,&matched,&wrapped,ctx);"),
                    "enum v8x_result __wrap_v8x_execute(", "extern enum v8x_result tb_experts_run(const struct v8x_plan *,const struct v8x_grant *,\n"
                    "    const struct v8x_callbacks *,void *);\nenum v8x_result __wrap_v8x_execute(")
    if unit.name != "tinybrain.c":
        return data
    data = edit(data, "static int mix(int layer, int count) {", EXPERTS + "static int mix(int layer, int count) {")
    return edit(data, "        enum v8x_result rc = v8x_bind_live(&plan, &exec_storage, &exec_order, &live, &grant, 0, (struct v8x_first_ids){1,1,1,1}, &cb, (void *)l);\n",
                "        static struct v8x_batch batches[EXPERTS];\n"
                "        uint8_t fan[EXPERTS] = {0};\n"
                "        for (int t = 0; t < count; ++t)\n            for (int r = 0; r < SELECTED; ++r) ++fan[tile[t].ffn.ids[r]];\n"
                "        plan = (struct v8x_plan){.batches = batches, .route_id = 1, .layer = (unsigned)layer, .positions = (unsigned)count};\n"
                "        unsigned char order_of[2 * EXPERTS];\n"
                "        unsigned visits = vs_guesses((unsigned)layer, order_of);     /* right guesses first (router_hint.py) */\n"
                "        for (unsigned e = 0; e < EXPERTS; ++e) order_of[visits++] = (unsigned char)e;\n"
                "        for (unsigned i = 0; i < visits; ++i) {\n            const unsigned e = order_of[i];\n"
                "            if (!fan[e]) continue;\n"
                "            batches[plan.count++] = (struct v8x_batch){.expert = (uint8_t)e, .count = fan[e], .down_id = 1};\n"
                "            fan[e] = 0;\n        }\n"
                "        enum v8x_result rc = exec_trace ? V8X_INVALID : V8X_OK;\n")


# Longest prompt pass (positions it computes) that uses each order: t64-sim's model, 32 and 24 prompt tokens less the
# three stored ones. --order-upto A:P sets others.
ORDER_UPTO = (29, 21)


def alternate_experts(unit, data, upto=ORDER_UPTO[0]):
    """--alternate-experts: in the prompt pass an expert many positions chose is followed by one few chose.

    The card reads ahead during the long ones. A position's sum waits for its four experts, so its order stays.
    """
    if unit.name != "tinybrain.c":
        return data
    key = "        enum v8x_result rc = exec_trace ? V8X_INVALID : V8X_OK;\n"
    return edit(data, key, f"        if (count > 1 && count <= {upto}) {{\n" + """            struct v8x_batch by[EXPERTS];
            unsigned n = plan.count;
            for (unsigned i = 0; i < n; ++i) {
                unsigned k = i;
                for (; k && by[k - 1].count < batches[i].count; --k) by[k] = by[k - 1];
                by[k] = batches[i];
            }
            for (unsigned i = 0; i < n; ++i) batches[i] = by[i & 1 ? n - 1 - i / 2 : i / 2];
        }
""" + key)


PAGE_ORDER = (0x13d2c200, 0x12000800, 0x13c1ba00, 0x13b18c00, 0x13a15e00, 0x12010400, 0x138f7c00, 0x12dd4600)


def page_order(unit, data, upto=ORDER_UPTO[1], opening=False):
    """--page-order: while the prompt is read, the card pages take turns in the order t64-sim's layout search found.

    Later tokens keep their order. A build whose pages lie elsewhere is refused. The reader starts drained, so
    every page is free when the order changes."""
    if unit.name != "native.c":
        return data
    base = [int(v.strip().rstrip("u"), 0) for v in
            re.search(r"mr_base\[MRP_STORAGE\]=\{([^}]*)\}", data).group(1).split(",")]
    slots = [int(v) for v in re.search(r"vs_slots\[\]=\{([^}]*)\}", data).group(1).split(",")]
    now = [0x12000800, 0x12010400] + [base[s] for s in slots]
    if sorted(now) != sorted(PAGE_ORDER):
        raise ValueError("--page-order: the card pages are " + " ".join(f"{v:#x}" for v in now))
    turn = ",".join(str(now.index(v)) for v in PAGE_ORDER)
    length = "JP_PROMPT_TOKENS-tb_opening" if opening else "JP_PROMPT_TOKENS"
    data = edit(data, "    for (unsigned i=0;i<4;i++) vs.guard[i]=v8c_peek(c,vs_guards[i]);\n    /* From here",
                f"""    static const uint8_t turn[VS_PAGES]={{{turn}}};
    static uint32_t home[VS_PAGES],room[VS_PAGES];
    static unsigned order_of;           /* phase the order was set for, plus one */
    if (!order_of) for (unsigned i=0;i<VS_PAGES;i++) home[i]=vs.source[i],room[i]=vs.size[i];
    unsigned first_token=rh.phase==1 && {length}<={upto}u;
    if (order_of!=1+first_token) {{
        if (vq.pi_put!=vq.released) v8c_retain(c,242);
        for (unsigned i=0;i<VS_PAGES;i++) {{
            unsigned p=first_token ? turn[i] : i;
            vs.source[i]=home[p]; vs.size[i]=room[p];
        }}
        vs.prior=0; vs.used=VS_WIDE; vs.page=VS_PAGES-1; order_of=1+first_token;
    }}
    for (unsigned i=0;i<4;i++) vs.guard[i]=v8c_peek(c,vs_guards[i]);
    /* From here""")
    return data


FOLD = """
/* q6d_fold() with two lanes per load; each value has the same operations in the same order. */
static void q6d_fold(const struct tb_pk_input *input, unsigned slab,
                     unsigned first, unsigned end, const uint8_t *packet, float *out)
{
    const float alpha = input->alpha[slab];
    out += 8 * first;
    for (unsigned i = first; i < end; ++i) {
        const uint8_t *tile = packet + (8 * slab + i) * JPD_STRIP_TILE_STRIDE;
        uint16_t *words = strip_raw[slab][i].words;
        data_cache_hit_invalidate(words, STRIP_RAW_BYTES);
#ifdef TB_PK_AUDIT
        tb_pk_audit_tile(words, false);
#endif
        const fl_word *raw = (const fl_word *)words, *meta = (const fl_word *)(tile + JPD_STRIP_WEIGHT_BYTES);
        for (unsigned j = 0; j < 4; ++j, out += 2) {
            const uint32_t hi = raw[j], lo = raw[j + 4], h = meta[j];
            const int32_t a = (int32_t)((hi & 0xffff0000u) | lo >> 16), b = (int32_t)(hi << 16 | (lo & 0xffffu));
            const uint32_t m = h >> 16 & 0x7fffu, n = h & 0x7fffu;
            float x, y;
            if (__builtin_expect(m - 0x400u < 0x7800u && n - 0x400u < 0x7800u, 1)) {
                const uint32_t p = ((m << 13) + 0x38000000u) | (h & 0x80000000u), q = ((n << 13) + 0x38000000u) | (h << 16 & 0x80000000u);
                memcpy(&x, &p, 4);
                memcpy(&y, &q, 4);
            } else {
                x = q6d_scale((uint16_t)(h >> 16));
                y = q6d_scale((uint16_t)h);
            }
            const float u = alpha * x, v = alpha * y, c = (float)a, d = (float)b;
            out[0] += c * u;
            out[1] += d * v;
        }
    }
}
"""


def quick_folds(unit, data):
    """--quick-folds (with --flow): packed_kernels.c sums the Q6 parts and the attention results two at a time,
    and a Q6 job clears its output and its first result places while the RSP works."""
    if unit.name != "packed_kernels.c":
        return data
    a = data.index("static void q6d_fold(")
    b = data.index("\n}\n", a) + 3
    data = data[:a] + FOLD.lstrip() + data[b:]
    a = data.index("bool tb_pk_project_q6_down(struct tb_pk_sp *sp, const struct tb_pk_input *input,\n")
    b = data.index("\n}\n", a) + 3
    body = data[a:b]
    body = edit(body, "    data_cache_hit_writeback_invalidate(strip_raw[0], 8 * STRIP_RAW_STRIDE);\n",
                "    if (!strip_clear) data_cache_hit_writeback_invalidate(strip_raw[0], 8 * STRIP_RAW_STRIDE);\n    strip_clear = false;\n")
    body = edit(body, "    memset(out, 0, 64 * sizeof *out);\n", "")
    body = edit(body, "        if (!s) {\n            tb_pk_q6_rest();\n",
                "        if (!s) {\n            memset(out, 0, 64 * sizeof *out);\n            tb_pk_q6_rest();\n")
    body = edit(body, "            Q6D_FOLD(q6d_fold(input, 0, 0, 8, packet, out));\n",
                "            Q6D_FOLD(q6d_fold(input, 0, 0, 8, packet, out));\n"
                "            data_cache_hit_writeback_invalidate(strip_raw[0], 8 * STRIP_RAW_STRIDE);\n            strip_clear = true;\n")
    data = data[:a] + "/* The places of the next job's first half are out of the cache already. */\nstatic bool strip_clear;\n" + body + data[b:]
    return edit(data, """        for (unsigned j = 0; j < 64; ++j)
            out[j] = (float)att_dot(flow_value[k], h, j) * flow_scale[k][h];
""", """    {
        const float scale = flow_scale[k][h];
        for (unsigned i = 0, j = 0; i < 8; ++i) {
            const fl_word *raw = (const fl_word *)&flow_value[k][i][h];
            for (unsigned n = 0; n < 4; ++n, j += 2) {
                const uint32_t lo = raw[n], hi = raw[n + 4];
                const float a = (float)(int32_t)((hi & 0xffff0000u) | lo >> 16), b = (float)(int32_t)(hi << 16 | (lo & 0xffffu));
                out[j] = a * scale;
                out[j + 1] = b * scale;
            }
        }
    }
""")


def short_chores(unit, data):
    """--short-chores (with --flow): scale a finished position in three parts, so that a part fits behind one RSP job."""
    if unit.name != "tinybrain.c":
        return data
    data = edit(data, """    const int t = chores.list[chores.scale++ & 63];
    norm_scale(t, norm_next, norm_sum[t]);
    norm_have[t] = norm_next_id + 1;
""", """    static unsigned part;
    static float inv;
    const int t = chores.list[chores.scale & 63];
    if (!part) {
        code_at[t] = 0;
        inv = 1.0f / sqrtf(norm_sum[t] / D + 1.0e-5f);
    }
    fl_norm(tile[t].residual + 256 * part, (const float *)norm_next + 256 * part, tile[t].x + 256 * part, 256, inv);
    if (++part < D / 256) return;
    part = 0;
    norm_inverse = inv;
    norm_have[t] = norm_next_id + 1;
    ++chores.scale;
""")
    return data
