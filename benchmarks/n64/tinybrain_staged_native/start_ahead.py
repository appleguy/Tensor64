"""Read the next token's first attention bands while the RSP scores this one's preview.

joint_wave_build.py --ahead N applies this to a --preview build. The preview lies in RDRAM, so
the cartridge bus and the card have nothing to do while it is scored. The first layer's attention
does not depend on the chosen word: its bands go to every landing but the first, which the
output layer uses as scratch memory. The queue then rests, its packets read but not used, until
the output layer has polled its rows and the next token starts.

N=2 also guesses the first layer's experts from the word's embedding (router_hint.py leaves
that layer out, because the queue is not open yet when its guess is due).

N=3 also makes every layer's guess one expert before the layer ahead of it ends, because the card
has nothing to read during that expert's down blocks. The router then sees a state without that
expert's part; the wave's order puts wrong guesses last, so it is mostly a low-ranked one.
"""
from mixed_direct_build import edit

AHEAD = """
/* The queue may stop and start again with packets that are read but not used. */
void vs_ahead(void)
{
    if (rh.phase<2) return;
    vs_start();
    vs.dense=0;
    vs.dense_end=RQ_BANDS/MRP_LAYERS;
    vs.batch=vs.count=0;
    vs.ring+=VS_RING-vs.ring%VS_RING+VS_BLOCK;
    for (;vs.dense<vs.dense_end;++vs.dense) {
        if (jpk_by_index[vs.dense]) continue;
        const struct jvt_packet *p=jvt_attn_keys+vs.dense;
        uint32_t from=vs.ring;
        if (from%VS_BLOCK+VS_BYTES(p->bytes)>VS_FIT) from+=VS_BLOCK-from%VS_BLOCK;
        if (from%VS_RING<VS_BLOCK || !vs_pi(p->source,p->bytes,0)) break;
        vq_poll();
    }
    vs_is_ahead=true;
}
static void vs_token(void)
{
    vs_start();
    if (!vs_is_ahead) {
        vs.dense=0;
        vs.dense_end=RQ_BANDS/MRP_LAYERS;
        vs.batch=vs.count=0;
    }
    vs_is_ahead=false;
    vs.token=true;
    VQ_EVENT(VR_FILL);
    vs_fill();
    VQ_EVENT(VR_CODE);
}
/* The first layer's guess is due before its attention. */
void vs_first(void)
{
    if (rh.phase>=2 && !vs.token && !rq.visited && rq.filled==RQ_BANDS && !vs.live) vs_token();
}
"""

SOONER = """
/* The down blocks of a wave's last expert are next, and all reads up to the next layer's experts
 * are in the queue. */
bool vs_sooner(void)
{
    return VS_EARLY && vs.token && vs.live && !ve.open && !vs.held && vs.batch==vs.count && vs.dense==vs.dense_end &&
        vs.layer+1u<MRP_LAYERS && mr_wave.next+MRD_PACKETS-MRD_GATE_PACKETS==mr_wave.limit;
}
"""
COMBINE = """
/* The state with every expert but `rank`, for hint() only: mix() adds all four in rank order when
 * the last is done, so the result has the same bits as without the early guess. */
static void combine_but(int rank) {
    struct token_state *s = &tile[0];
    const int i = (rank + 1) % SELECTED, j = (rank + 2) % SELECTED, k = (rank + 3) % SELECTED;
    const float *restrict a = s->ffn.result[i], *restrict b = s->ffn.result[j], *restrict c = s->ffn.result[k];
    const float pa = s->ffn.prob[i], pb = s->ffn.prob[j], pc = s->ffn.prob[k];
    const float *restrict state = s->residual;
    float *restrict guess = tile[1].residual;     /* free in a decode token, like hint()'s x */
    for (int n = 0; n < D; n += 2) {
        const float x = pa * a[n] + pb * b[n] + pc * c[n], y = pa * a[n + 1] + pb * b[n + 1] + pc * c[n + 1];
        guess[n] = state[n] + x;
        guess[n + 1] = state[n + 1] + y;
    }
}
"""


def native(data, level):
    if level > 2:
        data = edit(data, "    if (!vs_early_open() || vs.held || ", "    if (!(vs_early_open() || vs_sooner()) || vs.held || ")
        data = edit(data, "/* Start on the experts a layer will probably need,", SOONER + "\n/* Start on the experts a layer will probably need,")
        data = edit(data, "    if (!vs.live || vs.held || vs.batch!=vs.count || mr_wave.next!=mr_wave.limit)\n",
                    "    if (!vs.live || vs.held || (!ve.open && vs.batch!=vs.count) || mr_wave.next!=mr_wave.limit)\n")
    data = edit(data, "    if (vq.released!=vq.pi_put) v8c_retain(c,299);\n    while (vq.busy || ",
                "    if (vq.released!=vq.pi_put && !vs_is_ahead) v8c_retain(c,299);\n"
                "    while (vq.busy || vq.pi_done!=vq.pi_put || ")
    data = edit(data, "    if (vq.busy || vq.sd_done!=vq.sd_put || vq.released!=vq.pi_put)\n",
                "    if (vq.busy || vq.sd_done!=vq.sd_put || vq.pi_done!=vq.pi_put ||\n"
                "        (vq.released!=vq.pi_put && !vs_is_ahead))\n")
    data = edit(data, "/* All appended work done and released: the older readers may run. */\n",
                "static bool vs_is_ahead;                /* start_ahead.py */\n"
                "/* All appended work done and released: the older readers may run. */\n")
    data = edit(data, "/* Attention and head of a decode token. */\n", AHEAD + "\n/* Attention and head of a decode token. */\n")
    data = edit(data, """    if (!rq.visited) {
        vs_start();
        vs.dense=0;
        vs.dense_end=RQ_BANDS/MRP_LAYERS;
        vs.batch=vs.count=0;
        vs.token=true;
        VQ_EVENT(VR_FILL);
        vs_fill();
        VQ_EVENT(VR_CODE);
    }
""", "    if (!rq.visited && !vs.token) vs_token();\n")
    return edit(data, "    struct v8_image_c *c=&controller;\n    if (vs.token || !v8c_landing(ram,bytes) || v8c_tuple()!=V8C_BOOT) v8c_retain(c,231);\n",
                "    struct v8_image_c *c=&controller;\n    if (vs_is_ahead) vs_stop();\n"
                "    if (vs.token || !v8c_landing(ram,bytes) || v8c_tuple()!=V8C_BOOT) v8c_retain(c,231);\n")


def core(data, level):
    data = edit(data, "    if (!pv_turn(q,&al,&beta) || ", "    vs_ahead();\n    if (!pv_turn(q,&al,&beta) || ")
    data = edit(data, "static int output_head(const float *x)\n", "extern void vs_ahead(void);\nstatic int output_head(const float *x)\n")
    if level < 2:
        return data
    data = edit(data, "    if (!layer || !hint_router[layer]", "    if (!layer) vs_first();\n    if (!hint_router[layer]")
    data = edit(data, "extern bool vs_early_open(void);\n", "extern bool vs_early_open(void);\nextern void vs_first(void);\n")
    if level < 3:
        return data
    data = edit(data, "static bool exec_down(void *ctx, const struct v8x_batch *batch) {\n",
                COMBINE + "static bool exec_down(void *ctx, const struct v8x_batch *batch) {\n")
    data = edit(data, "    tbmt_switch(DOWN);\n    bool ok = ",
                "    if (batch->count == 1 && vs_sooner()) {\n        tbmt_switch(COMBINE);\n"
                "        combine_but(batch->consumers[0].rank);\n        hint_state = tile[1].residual;\n"
                "        const bool ok = hint((int)(l - layers) + 1);\n        hint_state = tile[0].residual;\n"
                "        if (!ok) return false;\n    }\n"
                "    tbmt_switch(DOWN);\n    bool ok = ")
    data = edit(data, "hint_router[layer] || !hint_norm[layer] || !vs_early_open()) return true;",
                "hint_router[layer] || !hint_norm[layer] || !(vs_early_open() || vs_sooner())) return true;")
    data = edit(data, "extern bool vs_early_open(void);\n", "extern bool vs_early_open(void), vs_sooner(void);\n")
    data = edit(data, "    fl_norm(tile[0].residual, (const float *)hint_norm[layer], x, D, norm_inverse);\n",
                "    fl_norm(hint_state, (const float *)hint_norm[layer], x, D, norm_inverse);\n")
    return edit(data, "static bool hint(int layer) {\n",
                "static const float *hint_state = tile[0].residual;\nstatic bool hint(int layer) {\n")


def apply(unit, data, level):
    if unit.name == "native.c":
        return native(data, level)
    return core(data, level) if unit.name == "tinybrain.c" else data

# Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c
