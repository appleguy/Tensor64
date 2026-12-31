"""--prompt-queue: the first token's attention blocks come through the queue, one session for
each matrix: the card writes a block to its place in cartridge memory (or to a scratch page when
the block will stay in RDRAM), and the bus brings it to the next free landing while the RSP
multiplies the block before it. Without it each block waits for the card and then for the bus."""
import re

from mixed_direct_build import edit

CODE = """
/* The first token's attention (prompt_attention.py). */
static bool pa_on;
#if JG_ACTIVE_DEMAND
static bool pa_cold(unsigned first,unsigned count) { return rq_cold_range(first,count); }
#else
static bool pa_cold(unsigned first,unsigned count)
{
    return rh.phase==1 && first==rq.visited && rq.filled==first && count && count<=RQ_BANDS-first;
}
static void rq_keep(unsigned first,unsigned count) { (void)first; (void)count; }
#endif
static bool pa_open(unsigned requests)
{
    static const uint32_t page[2]={VS_LOW,VS_HIGH};
    uint32_t used[2]={0,0};
    unsigned first=rq_index(),turn=0;
    if (pa_on || owner!=3 || !pa_cold(first,requests)) v8c_retain(&controller,243);
    vs_start();
    for (unsigned i=first;i<first+requests;i++) {
        const struct jvt_packet *p=jvt_attn_keys+i;
        const unsigned code=jpk_by_index[i];
        const uint32_t card=vf_card(&controller,p->lba,p->bytes/512u);  /* the copy with integer scales; vq_post() takes it as is */
        if (!code) {
            if (!vq_sd(card,p->bytes/512u,p->source,0) || !vs_pi(p->source,p->bytes,vq.sd_put))
                v8c_retain(&controller,243);
        } else {
            const struct jpk_band *band=jpk_bands+code-1u;
            if (band->lba!=p->lba || band->bytes!=p->bytes || p->bytes>VS_PAGE || jpk_ready[code-1u] ||
                !jpk_guard(band,true)) v8c_retain(&controller,243);
            vs.from[VQ_AT(vq.pi_put)]=vs.ring;
            if (!vq_sd(card,p->bytes/512u,page[turn],used[turn]) ||
                !vq_pi(jpk_addr(band),page[turn],p->bytes,vq.sd_put,0)) v8c_retain(&controller,243);
            used[turn]=vq.pi_put;
            turn^=1u;
        }
        jvs_bytes+=p->bytes;
        vq_poll();
    }
    return pa_on=true;
}
static const void *pa_read(void)
{
    const struct jvt_packet *p=jvt_attn_keys+rq_index();
    const struct jpk_band *band=jpk_find(p->lba,p->source,p->bytes);
    tbmt_read_begin();
    void *ram=vs_take();
    tbmt_read_end();
    if (jpk_active || (band && ram!=jpk_addr(band))) v8c_retain(&controller,243);
    packet_ready(&controller,ram,p->bytes);
    jpk_active=band;
    jpk_kind=JPK_FILL;
    return ram;
}
static void pa_release(void)
{
    const unsigned i=rq_index(),bytes=jvt_attn_keys[i].bytes;
    if (!pa_cold(i,1)) v8c_retain(&controller,243);
    if (jpk_active) jpk_release();
    rq_keep(i,1);
    ++rq.visited;
    ++rq.filled;
    ++rq.fills;
    rq.fill_bytes+=bytes;
    vs_give(bytes);
}
static void pa_close(void)
{
    pa_on=false;
    vs_stop();
}

/* Attention and head of a decode token. */
static bool vs_attention("""


def native(data):
    # The attention blocks lie in the packed image, which only the older readers were let into.
    old, found = re.subn(r"(?m)^#define VQ_ADMITTED\(lba,n\) (.+)$",
                         r"#define VQ_ADMITTED(lba,n) (\1 || ((n) && (n)<=256u && v8c_admitted(lba,n)))", data)
    if found != 1:
        raise RuntimeError(f"queue card range: {found} definitions")
    data = old
    data = edit(data, "\n/* Attention and head of a decode token. */\nstatic bool vs_attention(", CODE)
    data = edit(data, "        if (!hot) return false;\n", "        if (!hot) return pa_open(requests);\n")
    data = edit(data, "    if (rh.phase==1) return false;\n    if (rh.phase<2 || rh.phase>JP_PHASES || owner!=3",
                "    if (rh.phase==1) return pa_open(requests);\n    if (rh.phase<2 || rh.phase>JP_PHASES || owner!=3")
    data = edit(data, "bool jva_open(unsigned layer,unsigned role,unsigned requests)\n{",
                "static bool pa_on,pa_open(unsigned);\nstatic const void *pa_read(void);\nstatic void pa_release(void),pa_close(void);\n"
                "bool jva_open(unsigned layer,unsigned role,unsigned requests)\n{")
    data = edit(data, "const void *jva_read(unsigned request) { return ", "const void *jva_read(unsigned request) { return pa_on ? pa_read() : ")
    data = edit(data, "void jva_release(void) { if (vs_running())", "void jva_release(void) { if (pa_on) pa_release(); else if (vs_running())")
    return edit(data, "void jva_close(void)\n{\n", "void jva_close(void)\n{\n    if (pa_on) { pa_close(); return; }\n")


def keep_angles(data):
    """--keep-angles: the rotation angles of a position are the same in all twelve layers, so compute them once."""
    data = edit(data, "static float phase_cos[DIM / 2], phase_sin[DIM / 2], frequency[DIM / 2];",
                "static float frequency[DIM / 2];\n"
                "static struct { int at; float cos[DIM / 2], sin[DIM / 2]; } angles[TILE], *angle;   /* at: position+1 */\n"
                "#define phase_cos angle->cos\n#define phase_sin angle->sin")
    return edit(data, "    for (int j = 0; j < DIM / 2; ++j) {\n        phase_cos[j] = cosf(pos * frequency[j]);\n"
                "        phase_sin[j] = sinf(pos * frequency[j]);\n    }\n",
                "    angle = angles + t;\n    if (angle->at != pos + 1) {\n"
                "        for (int j = 0; j < DIM / 2; ++j) {\n            phase_cos[j] = cosf(pos * frequency[j]);\n"
                "            phase_sin[j] = sinf(pos * frequency[j]);\n        }\n        angle->at = pos + 1;\n    }\n")


LATE = """
/* CPU work that waits for a block's results runs behind the start of the next RSP job (--beside,
 * prompt_attention.py): 64 rows at a time, each value with the same operations in the same order. */
enum { LATE_ACT = 1, LATE_QUERY, LATE_KEY, LATE_ADD, LATE_SUM };
#define LATE(kind, t, block, rank) ((uint32_t)(kind) << 24 | (uint32_t)(t) << 16 | (uint32_t)(block) << 8 | (uint32_t)(rank))
extern uint32_t ov_after;       /* what to do with the rows of the next job */
static uint32_t late;           /* rows that are there, work not done */
static unsigned char sum_ranks[TILE][D / 64], sum_done[TILE];
static struct { const struct matvec *jobs; unsigned at, count, cols; enum tb_pk_format format; bool shared; } inputs;
extern bool tb_pk_q4f_done(void);
static bool input_ready[TILE];
_Static_assert(KV == 4 * DIM && D == 12 * DIM && DIM == 64 && SELECTED == 4 && TILE <= 256, "blocks of 64 rows");
static void act_band(const float *gate, float *up);
/* The state's blocks become final in order, so their squares add up in the order of one pass. */
static float norm_sum[TILE];
static void late_norm(int t, unsigned block) {
    if (!norm_next) return;
    const float *state = tile[t].residual + 64 * block;
    float sum = block ? norm_sum[t] : 0;
    for (int i = 0; i < 64; ++i) sum += state[i] * state[i];
    norm_sum[t] = sum;
    if (block != D / 64 - 1) return;
    if (chores.end - chores.code == 64) ++chores.code;
    chores.list[chores.end++ & 63] = t;
}
/* What a finished position needs next, one short piece behind each job: its norm, then the codes of
 * the norm in three pieces. They stand where the gates' codes are: Q, K and the experts share them. */
static void chore_scale(void) {
    const int t = chores.list[chores.scale++ & 63];
    norm_scale(t, norm_next, norm_sum[t]);
    norm_have[t] = norm_next_id + 1;
}
static bool code_piece(int t) {
    if (!tb_pk_prepare_slab(&packed_gate_input[t], tile[t].x, code_at[t])) return false;
    ++code_at[t];
    return true;
}
static bool code_input(int t) {
    while (code_at[t] < 3) if (!code_piece(t)) return false;
    return true;
}
static bool chore(void) {
    if (chores.scale != chores.end) { chore_scale(); return true; }
    while (chores.code != chores.end && code_at[chores.list[chores.code & 63]] == 3) ++chores.code;
    if (chores.code == chores.end) return false;
    if (!code_piece(chores.list[chores.code & 63])) ++chores.code;     /* the job that needs it reports it */
    return true;
}
static void late_run(void) {
    const uint32_t w = late;
    if (!w) return;
    late = 0;
    const unsigned t = w >> 16 & 255u, block = w >> 8 & 255u, row = 64 * block, rank = w & 255u;
    struct token_state *s = &tile[t];
    switch (w >> 24) {
    case LATE_ACT:
        act_band(s->ffn.gate + row, s->ffn.up + row);
        break;
    case LATE_QUERY:            /* a block is a head: turned, then coded for the RSP in its place */
        turn_to(t);
        rotate(s->attn.q + row, DIM);
        if (!tb_pk_q_codes(s->attn.q + row, (int16_t *)s->attn.q + row, &q_scale[t][block])) kv_failed = true;
        break;
    case LATE_KEY:
        turn_to(t);
        rotate(s->attn.k + row, DIM);
        if (!tb_pk_kv_key(&kv_rows[rank], block, position + t, s->attn.k + row)) kv_failed = true;
        break;
    case LATE_ADD: {
        float *restrict to = s->residual + row;
        const float *restrict from = s->attn.q + row;
        for (int j = 0; j < 64; ++j) to[j] += from[j];
        late_norm(t, block);
        break;
    }
    case LATE_SUM: {
        if (++sum_ranks[t][block] != SELECTED) break;
        float *restrict to = s->residual + row;
        const float *restrict a = s->ffn.result[0] + row, *restrict b = s->ffn.result[1] + row,
                    *restrict c = s->ffn.result[2] + row, *restrict d = s->ffn.result[3] + row;
        const float pa = s->ffn.prob[0], pb = s->ffn.prob[1], pc = s->ffn.prob[2], pd = s->ffn.prob[3];
        for (int j = 0; j < 64; ++j) to[j] += pa * a[j] + pb * b[j] + pc * c[j] + pd * d[j];
        ++sum_done[t];
        late_norm(t, block);
        break;
    }
    }
}
void tb_late(uint32_t work) { late_run(); late = work; }
/* The next router is packed beside the attention before it, a little behind each job. */
extern int tb_pk_router_pack_step(struct tb_pk_router *, const uint8_t *, unsigned);
extern uint8_t *jd_router_home(const uint8_t *, uint32_t);
static bool rt_packed[LAYERS];
static struct { struct tb_pk_router *to; const uint8_t *from; int layer; unsigned step; } packing;
static bool pack_ahead(int layer, uint32_t offset) {
    if (!layer || rt_packed[layer]) return true;        /* the first one's place is its own source */
    const uint8_t *from = jd_fetch(offset, EXPERTS * D * 4, buffer);
    if (!from) return false;
    if (from == buffer) return true;
    uint8_t *to = jd_router_home(from, sizeof *packing.to);
    if (!to || ((uintptr_t)from & 3) || to + sizeof *packing.to > from + 4 * D) return false;
    packing = (__typeof__(packing)){(void *)to, from, layer, 0};
    return true;
}
static bool pack_some(void) {
    const int done = tb_pk_router_pack_step(packing.to, packing.from, packing.step++);
    if (done > 0) rt_packed[packing.layer] = true;
    if (done) packing.to = NULL;
    return done >= 0;
}
void tb_beside(void) {
    late_run();
    if (!inputs.jobs) return;
    for (unsigned i = inputs.at; i < inputs.count; ++i) {
        if (inputs.shared) {
            if (code_at[i] == 3) continue;
            code_piece(i);
            return;
        }
        if (input_ready[i]) continue;
        input_ready[i] = tb_pk_prepare(&projection_input[i], inputs.format, inputs.jobs[i].in, inputs.cols);
        return;
    }
    if (tb_pk_q4f_done() || chore()) return;
    if (packing.to) pack_some();
}
static unsigned char down_tile[TILE], down_rank[TILE];
"""


def _attention(data):
    """The history's codes one head at a time, and queries that arrive as codes."""
    a = data.index("bool tb_pk_kv_append(struct tb_pk_kv *kv, unsigned pos, const float *key, const float *value)\n{")
    b = data.index("    kv->live = pos + 1;\n    return true;\n}\n", a)
    data = data[:a] + """typedef int16_t att_word __attribute__((__may_alias__));
/* One head of 64 to its codes, which may take the place of the floats. */
bool tb_pk_q_codes(const float *q, int16_t *codes, float *scale)
{
    att_word *to = codes;
    if (!att_scale(q, 32767.f, scale))
        return false;
    const float inv = *scale ? 1.f / *scale : 0.f;
    for (unsigned j = 0; j < 64; ++j)
        to[j] = att_code(q[j], inv, 32767);
    return true;
}

bool tb_pk_kv_key(struct tb_pk_kv *kv, unsigned k, unsigned pos, const float *key)
{
    float ks;
    if (k >= 4 || pos >= 128 || !att_scale(key, 127.f, &ks))
        return false;
    kv->ks[k][pos] = ks;
    const float ki = ks ? 1.f / ks : 0.f;
    int8_t *to = &kv->key[k][pos / 8][0][pos % 8];
    for (unsigned i = 0; i < 64; ++i, to += 8)
        *to = att_code(key[i], ki, 127);
    data_cache_hit_writeback(kv->key[k][pos / 8], 512);
    return true;
}

/* A Q4 input in three calls, slab 0 first. */
bool tb_pk_prepare_slab(struct tb_pk_input *to, const float *x, unsigned slab)
{
    to->cols = 0;
    to->fixed[slab] = false;
    if (!fl_prepare_q4(to->act.q4[slab], &to->alpha[slab], x + 256 * slab)) return false;
    to->format = TB_PK_Q4;
    if (slab == 2) to->cols = 768;
    return true;
}

/* The values of a position whose keys are there. */
bool tb_pk_kv_value(struct tb_pk_kv *kv, unsigned pos, const float *value)
{
    if (!kv || !value || pos >= 128 || (pos && kv->live != pos))
        return false;
    kv->live = 0;
    for (unsigned k = 0; k < 4; ++k, value += 64) {
        float vs;
        if (!att_scale(value, 127.f, &vs))
            return false;
        kv->vs[k][pos] = vs;
        const float vi = vs ? 1.f / vs : 0.f;
        for (unsigned i = 0; i < 8; ++i) {
            for (unsigned j = 0; j < 8; ++j)
                kv->value[k][i][pos][j] = att_code(value[8 * i + j], vi, 127);
            data_cache_hit_writeback(kv->value[k][i][pos & ~1u], 16);
        }
    }
""" + data[b:]
    data = edit(data, "static bool att_launch(const struct tb_pk_kv *kv, unsigned k, unsigned live, bool av)",
                "static bool att_launch(const struct tb_pk_kv *kv, unsigned k, unsigned live, bool av, const int16_t *operand)")
    data = edit(data, "    data_cache_hit_writeback(att_operand, 6 * depth);\n", "    data_cache_hit_writeback(operand, 6 * depth);\n")
    data = edit(data, "    SP_DMEM[CONFIG / 4] = PhysicalAddr(att_operand);\n", "    SP_DMEM[CONFIG / 4] = PhysicalAddr(operand);\n")
    # The declaration and the definition.
    old = "                  const float *q, float *out, void (*softmax)(float *, int))"
    if data.count(old) != 2:
        raise RuntimeError("tb_pk_attend")
    data = data.replace(old, "                  const int16_t *q, const float *scale, float *out, void (*softmax)(float *, int))")
    data = edit(data, """        for (unsigned h = 0; h < 3; ++h, q += 64) {
            if (!att_scale(q, 32767.f, &qs[h]))
                return false;
            const float inv = qs[h] ? 1.f / qs[h] : 0.f;
            for (unsigned j = 0; j < 64; ++j)
                att_operand[64 * h + j] = att_code(q[j], inv, 32767);
        }
        if (!att_launch(kv, k, live, false))
""", """        for (unsigned h = 0; h < 3; ++h) qs[h] = *scale++;
        const int16_t *codes = q;
        q += 3 * 64;
        if (!att_launch(kv, k, live, false, codes))
""")
    return edit(data, "        if (!att_launch(kv, k, live, true))\n", "        if (!att_launch(kv, k, live, true, att_operand))\n")


def beside(unit, data):
    """--beside (needs --keep-angles): the CPU's work on each 64 results, and the next position's input, run while
    the RSP multiplies: activation, rotation, both sums into the state, both norms, input codes."""
    if unit.name == "packed_kernels.c":
        data = _attention(data)
        # The first half of a Q6 block has no results to fold yet.
        data = edit(data, "        if (s) {\n            Q6D_FOLD(q6d_fold(input, 0, 0, 8, packet, out));\n",
                    "        if (!s) {\n            tb_pk_q6_rest();\n            tb_beside();\n"
                    "            data_cache_hit_writeback_invalidate(strip_raw[1], 8 * STRIP_RAW_STRIDE);\n        }\n"
                    "        if (s) {\n            Q6D_FOLD(q6d_fold(input, 0, 0, 8, packet, out));\n")
        data = edit(data, "    for (unsigned s = 0; s < 2; ++s)\n        data_cache_hit_writeback_invalidate(strip_raw[s], 8 * STRIP_RAW_STRIDE);\n",
                    "    data_cache_hit_writeback_invalidate(strip_raw[0], 8 * STRIP_RAW_STRIDE);\n")
        data = edit(data, "    Q6D_FOLD(q6d_fold(input, 1, 4, 8, packet, out));\n    return true;\n",
                    "    q6_rest = (__typeof__(q6_rest)){input, packet, out};\n    return true;\n")
        return edit(data, "bool tb_pk_project_q6_down(struct tb_pk_sp *sp, const struct tb_pk_input *input,\n"
                    "                           const void *packet, size_t bytes, unsigned rows, float *out)\n{",
                    "extern void tb_beside(void);\n"
                    "/* The last tiles of a finished block, folded behind the next launch. Its bytes stay until then. */\n"
                    "static struct { const struct tb_pk_input *input; const uint8_t *packet; float *out; } q6_rest;\n"
                    "void tb_pk_q6_rest(void)\n{\n    if (!q6_rest.input) return;\n"
                    "    Q6D_FOLD(q6d_fold(q6_rest.input, 1, 4, 8, q6_rest.packet, q6_rest.out));\n    q6_rest.input = NULL;\n}\n"
                    "bool tb_pk_project_q6_down(struct tb_pk_sp *sp, const struct tb_pk_input *input,\n"
                    "                           const void *packet, size_t bytes, unsigned rows, float *out)\n{")
    if unit.name == "native.c":
        data = edit(data, "static struct { struct tb_pk_sp *sp; float *out; unsigned slot,bytes; bool on,owed; } ov;",
                    "static struct { struct tb_pk_sp *sp; float *out; uint32_t after; unsigned slot,bytes; bool on,owed; } ov;\n"
                    "uint32_t ov_after;                    /* the CPU's work on the next job's rows */\n"
                    "extern void tb_late(uint32_t);")
        data = edit(data, "    ov_finish(ov.out,ov.slot,owed,ov.bytes);\n",
                    "    ov_finish(ov.out,ov.slot,owed,ov.bytes);\n    if (ov.after) tb_late(ov.after);\n    ov.after=0;\n")
        return edit(data, ".slot=(unsigned)slot,.on=true};\n    if (was.on) ov_finish(was.out,was.slot,was.owed,was.bytes);\n",
                    ".after=ov_after,.slot=(unsigned)slot,.on=true};\n    ov_after=0;\n"
                    "    if (was.on) {\n        ov_finish(was.out,was.slot,was.owed,was.bytes);\n"
                    "        if (was.after) tb_late(was.after);\n    }\n")
    if unit.name != "tinybrain.c":
        return data
    # Norms: one position at a time, and the weights of the next one at hand.
    data = edit(data, "static int norm(uint32_t offset, int count, int id) {\n", """static const uint8_t *norm_next;        /* weights of the next norm, or none */
static int norm_next_id, norm_have[TILE];       /* the norm a position already has, plus one */
static unsigned char code_at[TILE];             /* pieces of 256 of tile[t].x that are coded */
static struct { unsigned scale, code, end; unsigned char list[64]; } chores;
static void chore_scale(void);
extern bool tb_pk_prepare_slab(struct tb_pk_input *, const float *, unsigned);
static const uint8_t *norm_fetch(uint32_t offset, int id) {
""")
    data = edit(data, "    if (!weights) return fail(\"dense norm\");\n", "    if (!weights) return NULL;\n")
    data = edit(data, "        norm_native[id] = weights != buffer;\n    }\n    for (int t = 0; t < count; ++t) {\n",
                "        norm_native[id] = weights != buffer;\n    }\n    return weights;\n}\n"
                "static void norm_one(int t, const uint8_t *weights) {\n")
    data = edit(data, "        for (int i = 0; i < D; ++i) sum += state[i] * state[i];\n        float inv =",
                "        for (int i = 0; i < D; ++i) sum += state[i] * state[i];\n        norm_scale(t, weights, sum);\n}\n"
                "static void norm_scale(int t, const uint8_t *weights, float sum) {\n        code_at[t] = 0;\n        const float *state = tile[t].residual;\n        float inv =")
    data = edit(data, "static void norm_one(int t, const uint8_t *weights) {\n",
                "static void norm_scale(int, const uint8_t *, float);\nstatic void norm_one(int t, const uint8_t *weights) {\n")
    data = edit(data, "        norm_weights = weights != buffer ? weights : NULL;\n    }\n    return 0;\n}\n", """}
static void norm_ahead(uint32_t offset, int id) {
    const uint8_t *weights = norm_fetch(offset, id);
    norm_next = weights == buffer ? NULL : weights;
    norm_next_id = id;
}
static int norm(uint32_t offset, int count, int id) {
    while (chores.scale != chores.end) chore_scale();
    norm_next = NULL;
    const uint8_t *weights = norm_fetch(offset, id);
    if (!weights) return fail("dense norm");
    for (int t = 0; t < count; ++t) {
        if (norm_have[t] != id + 1) norm_one(t, weights);
        norm_have[t] = 0;
    }
    norm_weights = weights != buffer ? weights : NULL;
    return 0;
}
""")
    # Rotation.
    data = edit(data, "static void append_attention(int layer, int t, int query) {\n    const int pos = position + t;\n"
                "    float *q = tile[t].attn.q, *k = tile[t].attn.k, *v = tile[t].attn.v;\n"
                "    float *attended = tile[t].attn.attended;\n",
                "static void turn_to(int t) {\n    const int pos = position + t;\n")
    data = edit(data, "        angle->at = pos + 1;\n    }\n    if (query) rotate(q, D);\n    rotate(k, KV);\n",
                "        angle->at = pos + 1;\n    }\n}\n"
                "static void append_attention(int layer, int t, int query) {\n    const int pos = position + t;\n"
                "    float *q = tile[t].attn.q, *k = tile[t].attn.k, *v = tile[t].attn.v;\n"
                "    float *attended = tile[t].attn.attended;\n")
    data = edit(data, "static void append_attention(int layer, int t, int query) {",
                "extern bool tb_pk_q_codes(const float *, int16_t *, float *), tb_pk_kv_key(struct tb_pk_kv *, unsigned, unsigned, const float *);\n"
                "extern bool tb_pk_kv_value(struct tb_pk_kv *, unsigned, const float *);\nextern void tb_pk_q6_rest(void);\n"
                "static float q_scale[TILE][HEADS];\n"
                "_Static_assert(__builtin_offsetof(struct token_state, attn.q) % 16 == 0, \"query codes are read by the RSP\");\n"
                "static void append_attention(int layer, int t, int query) {")
    data = edit(data, "!tb_pk_kv_append(&kv_rows[layer], pos, k, v)", "!tb_pk_kv_value(&kv_rows[layer], pos, v)")
    data = edit(data, "&kv_rows[layer], pos + 1, q, attended, softmax)", "&kv_rows[layer], pos + 1, (const int16_t *)q, q_scale[t], attended, softmax)")
    data = edit(data, "    float *q = tile[t].attn.q, *k = tile[t].attn.k, *v = tile[t].attn.v;\n    float *attended = tile[t].attn.attended;\n",
                "    float *q = tile[t].attn.q, *v = tile[t].attn.v;\n    float *attended = tile[t].attn.attended;\n")
    data = edit(data, "                  const float *q, float *out, void (*softmax)(float *, int));",
                "                  const int16_t *q, const float *scale, float *out, void (*softmax)(float *, int));")
    data = edit(data, "static int project_matrix(unsigned layer,enum v8_role role,",
                LATE + "static int project_matrix(unsigned layer,enum v8_role role,")
    data = edit(data, "        for (unsigned i=role==V8_ATTN_Q ? 0 : first;i<count;i++)\n"
                "            if (!tb_pk_prepare(&projection_input[i],f,jobs[i].in,cols)) goto fault;\n    }\n",
                "        for (unsigned i=0;i<count;i++) input_ready[i]=false;\n    }\n")
    data = edit(data, "        if (down) {\n            jv_down_release();", "        if (half) tb_pk_q6_rest();\n        if (down) {\n            jv_down_release();")
    data = edit(data, "    const bool attention=!down && jva_open(",
                "    const bool shared=role==V8_ATTN_Q || role==V8_ATTN_K;\n"
                "    struct tb_pk_input *const coded=shared ? packed_gate_input : projection_input;\n"
                "    inputs=(__typeof__(inputs)){jobs,first,count,cols,f,shared};\n    const bool attention=!down && jva_open(")
    data = edit(data, "            if (!tb_pk_project(&packed_sp,&projection_input[i],packet,bytes,64,jobs[i].out+row))\n"
                "                goto fault;\n", """            if (shared) {
                if (!code_input(i)) goto fault;
            } else if (!input_ready[i] && !(input_ready[i]=tb_pk_prepare(&projection_input[i],f,jobs[i].in,cols))) goto fault;
            inputs.at=i+1u;
            ov_after=down ? LATE(LATE_SUM,down_tile[i],row/64u,down_rank[i]) : role==V8_ATTN_O ? LATE(LATE_ADD,i,row/64u,0) :
                role==V8_ATTN_Q ? LATE(LATE_QUERY,i,row/64u,0) :
                role==V8_ATTN_K ? LATE(LATE_KEY,i,row/64u,layer) : 0;
            if (!tb_pk_project(&packed_sp,&coded[i],packet,bytes,64,jobs[i].out+row))
                goto fault;
            if (ov_after) {     /* a kernel that waits for its own rows */
                tb_late(ov_after);
                ov_after=0;
            } else tb_beside();
""")
    data = edit(data, "    if (!tb_pk_drain(&packed_sp)) return fail(\"packed projection drain\");\n",
                "    inputs.jobs=NULL;\n    if (!tb_pk_drain(&packed_sp)) return fail(\"packed projection drain\");\n    late_run();\n")
    data = edit(data, "fault:\n    jva_abort();\n    tb_pk_drain(&packed_sp);\n    return fail(\"packed projection\");",
                "fault:\n    inputs.jobs=NULL;\n    jva_abort();\n    tb_pk_drain(&packed_sp);\n    return fail(\"packed projection\");")
    data = edit(data, "    if (count == 1 && !hint(layer)) return fail(\"router guess\");\n",
                "    if (count == 1 && !hint(layer)) return fail(\"router guess\");\n"
                "    if (count > 1 && !first) norm_ahead(l->ffn_norm, 2 * layer + 1);\n"
                "    if (count > 1 && !pack_ahead(layer, l->router)) return fail(\"router ahead\");\n")
    data = edit(data, "    if (rt_packed[layer]) return true;\n", "    while (packing.to) if (!pack_some()) return false;\n    if (rt_packed[layer]) return true;\n")
    data = edit(data, "    if (project_matrix(layer,V8_ATTN_O,0,jobs,count,first)) return -1;\n    for (int i = first; i < count; ++i)\n"
                "        for (int j = 0; j < D; ++j) tile[i].residual[j] += tile[i].attn.q[j];\n",
                "    if (project_matrix(layer,V8_ATTN_O,0,jobs,count,first)) return -1;\n")
    data = edit(data, "        if (!route(&tile[t])) return fail(\"RSP router\");\n",
                "        extern const float *tb_pk_router_next;\n        tb_pk_router_next = t + 1 < count ? tile[t + 1].x : NULL;\n"
                "        if (!route(&tile[t])) return fail(\"RSP router\");\n")
    # Experts.
    data = edit(data, "static bool exec_down(void *ctx, const struct v8x_batch *batch) {\n", """static void act_band(const float *gate, float *up) {
    for (int i = 0; i < 64; ++i) {
        float a = gate[i], size = fabsf(a), at = size * 16.0f, half = 0.5f;
        if (at < 160.0f) {
            const float *chord = act_chords[(int)at];
            half = chord[0] + chord[1] * at;
        }
        up[i] *= 0.5f * a + size * half;
    }
}
static bool exec_down(void *ctx, const struct v8x_batch *batch) {
    late_run();
""")
    data = edit(data, "        float *gate = tile[c->tile].ffn.gate, *up = tile[c->tile].ffn.up;\n        act_gate(gate, up);\n",
                "        float *up = tile[c->tile].ffn.up;\n        down_tile[j] = c->tile;\n        down_rank[j] = c->rank;\n")
    data = edit(data, "static void act_gate(", "static __attribute__((unused)) void act_gate(")
    data = edit(data, "    jip_role=op->role==V8A_GATE ? 3u : 4u;\n"
                "    return tb_pk_project(&packed_sp, &packed_gate_input[t], payload, op->valid_bytes, 64, out + op->row_start);\n",
                """    jip_role=op->role==V8A_GATE ? 3u : 4u;
    if (!code_input(t)) return false;
    ov_after = op->role == V8A_GATE ? 0 : LATE(LATE_ACT, t, op->row_start / 64u, 0);
    if (!tb_pk_project(&packed_sp, &packed_gate_input[t], payload, op->valid_bytes, 64, out + op->row_start) || ov_after)
        return false;
    late_run();
    for (unsigned j = i + 1; j < batch->count; ++j) {
        const unsigned n = batch->consumers[j].tile;
        if (code_at[n] == 3) continue;
        code_piece(n);
        return true;
    }
    if (!tb_pk_q4f_done()) chore();
    return true;
""")
    data = edit(data, "        if (packed_reader && !tb_pk_prepare(&packed_gate_input[t], TB_PK_Q4, tile[t].x, D))\n"
                "            return fail(\"packed gate preparation failed\");\n",
                "        sum_done[t] = 0;\n        memset(sum_ranks[t], 0, sizeof sum_ranks[t]);\n")
    data = edit(data, "        /* All four experts' gate/up pairs share this normalized input. */\n"
                "        tb_v8_prepare(tile[t].x, D, &gate_input[t]);\n", "")
    data = edit(data, "        } else {\n            for (int e = 0; e < EXPERTS; ++e) if (expert(l, e, count)) return -1;\n",
                "        } else {\n            for (int t = 0; t < count; ++t) {\n"
                "                if (!tb_pk_prepare(&packed_gate_input[t], TB_PK_Q4, tile[t].x, D)) return fail(\"packed gate preparation failed\");\n"
                "                tb_v8_prepare(tile[t].x, D, &gate_input[t]);\n            }\n"
                "            for (int e = 0; e < EXPERTS; ++e) if (expert(l, e, count)) return -1;\n")
    data = edit(data, "        fl_combine(s->residual, s->ffn.result[0], s->ffn.prob, D);\n",
                "        if (sum_done[t] != D / 64) fl_combine(s->residual, s->ffn.result[0], s->ffn.prob, D);\n")
    return edit(data, "    if (norm(l->ffn_norm, count, 2 * layer + 1)) return -1;\n",
                "    if (norm(l->ffn_norm, count, 2 * layer + 1)) return -1;\n"
                "    if (count > 1 && layer + 1 < LAYERS) norm_ahead(layers[layer + 1].attn_norm, 2 * layer + 2);\n")


EXP = """/* e^z for the attention weights, -80 <= z <= 0, in double: 2^(k/32) from the table times a cubic,
 * the method and constants of Arm's optimized-routines expf (MIT). Within 0.51 units of the last place. */
static float quick_exp(float z) {
    static const uint64_t table[32] = {
    0x3ff0000000000000ull, 0x3fefd9b0d3158574ull, 0x3fefb5586cf9890full, 0x3fef9301d0125b51ull,
    0x3fef72b83c7d517bull, 0x3fef54873168b9aaull, 0x3fef387a6e756238ull, 0x3fef1e9df51fdee1ull,
    0x3fef06fe0a31b715ull, 0x3feef1a7373aa9cbull, 0x3feedea64c123422ull, 0x3feece086061892dull,
    0x3feebfdad5362a27ull, 0x3feeb42b569d4f82ull, 0x3feeab07dd485429ull, 0x3feea47eb03a5585ull,
    0x3feea09e667f3bcdull, 0x3fee9f75e8ec5f74ull, 0x3feea11473eb0187ull, 0x3feea589994cce13ull,
    0x3feeace5422aa0dbull, 0x3feeb737b0cdc5e5ull, 0x3feec49182a3f090ull, 0x3feed503b23e255dull,
    0x3feee89f995ad3adull, 0x3feeff76f2fb5e47ull, 0x3fef199bdd85529cull, 0x3fef3720dcef9069ull,
    0x3fef5818dcfba487ull, 0x3fef7c97337b9b5full, 0x3fefa4afa2a490daull, 0x3fefd0765b6e4540ull,
    };
    union { double d; uint64_t u; } k, s;
    const double x = z * 0x1.71547652b82fep+5;
    k.d = x + 0x1.8p+52;
    const uint32_t i = (uint32_t)k.u;
    const double r = x - (k.d - 0x1.8p+52), r2 = r * r;
    s.u = table[i & 31] + ((uint64_t)i << 47);
    return (float)((((0x1.c6af84b912394p-20 * r + 0x1.ebfce50fac4f3p-13) * r2) + (0x1.62e42ff0c52d6p-6 * r + 1.0)) * s.d);
}
"""


def quick_exp(data):
    """--quick-exp: the softmax of the attention with a short e^z."""
    data = edit(data, "static void softmax(float *p, int count) {", EXP + "static void softmax(float *p, int count) {")
    return edit(data, "0.0f : expf(z);", "0.0f : quick_exp(z);")


def say_fault(data):
    """The same for the model code: the address of the message. Of the first matrices also the word sum of every
    block as the RSP reads it, and of the results, to compare two readers."""
    data = edit(data, "static int project_matrix(unsigned layer,", """extern void disable_interrupts(void),enable_interrupts(void);
static void say_word(uint32_t word)
{
    disable_interrupts();
    while (*(volatile uint32_t *)0xa4600010u&3u) {}
    *(volatile uint32_t *)0xbfff0000u=word;
    while (*(volatile uint32_t *)0xa4600010u&3u) {}
    enable_interrupts();
}
static unsigned said;
static uint32_t say_add(const void *from,unsigned bytes)
{
    uint32_t sum=0;
    for (unsigned i=0;i<bytes/4u;i++) sum=(sum<<1|sum>>31)+((const uint32_t *)from)[i];
    return sum;
}
static int project_matrix(unsigned layer,""")
    data = edit(data, "        if (!packet) goto fault;\n        for (unsigned i=first;i<count;i++) {\n            jip_role=down",
                "        if (!packet) goto fault;\n        if (!down && !layer && count==1 && said++<90u) {\n"
                "            say_word((uint32_t)packet); say_word(say_add((const void *)((uint32_t)packet|0x20000000u),bytes<27648u ? bytes : 27648u));\n        }\n"
                "        for (unsigned i=first;i<count;i++) {\n            jip_role=down")
    return edit(data, "    if (!error) error = message;\n", "    if (!error) error = message;\n    say_word((uint32_t)message);\n") \
        .replace("static int fail(const char *message) {", "static void say_word(uint32_t);\nstatic int fail(const char *message) {", 1)


def say_places(data):
    """Each place that can spoil the history says its number."""
    parts = data.split("kv_failed = true;")
    return parts[0] + "".join(f"{{ say_word(0xfa110000u|{i}u); kv_failed = true; }}" + part for i, part in enumerate(parts[1:]))


def say_halt(data):
    """--say-halt: a stopped reader names its code and caller once (emulator work only)."""
    data = edit(data, "static __attribute__((noreturn)) void v8c_retain(struct v8_image_c *c,uint32_t reason)\n{",
                "static uint32_t v8c_peek(struct v8_image_c *,uint32_t);\nstatic inline uint32_t v8c_tuple(void);\n"
                "static __attribute__((noreturn)) void v8c_retain(struct v8_image_c *c,uint32_t reason)\n{")
    data = edit(data, "\nstatic void sc_report(unsigned end)\n", "\nvoid say_state(uint32_t *v)\n{\n    v[0]=vq.pi_done; v[1]=vq.pi_put; v[2]=vq.released;\n"
                "    v[3]=(uint32_t)vq.busy|(uint32_t)(uintptr_t)vq_next.ram<<4; v[4]=vq.pi[VQ_AT(vq.pi_done)].source;\n}\nstatic void sc_report(unsigned end)\n")
    return edit(data, "    c->failure=reason;\n    c->quiesced=false;\n",
                "    const uint32_t before=c->failure;\n    c->failure=reason;\n    c->quiesced=false;\n"
                "    const uint32_t say[]={reason,before,(uint32_t)__builtin_return_address(0),v8c_tuple(),c->calls,c->armed,\n"
                "        c->restored,c->epoch,sc64aux_pi_reset_count(),c->active|c->acquired<<1|c->quiesced<<2};\n"
                "    for (unsigned i=0;i<sizeof say/sizeof *say;i++) {\n"
                "        while (*PI_STATUS&3u) {}\n"
                "        *(volatile uint32_t *)0xbfff0000u=say[i];\n"
                "    }\n"
                "    while (*PI_STATUS&3u) {}\n"
                "    if (!(v8c_peek(c,V8C_LIST)&0x80008000u))\n"
                "        fprintf(stderr,\"TBDS,HALT,code=%lu,from=%p\\n\",(unsigned long)reason,__builtin_return_address(0));\n")


def apply(unit, data):
    return native(data) if unit.name == "native.c" else data


# Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c
