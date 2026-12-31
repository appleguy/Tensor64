"""Read the next token's first attention bands while the RSP scores this one's preview.

joint_wave_build.py --ahead N applies this to a --preview build. The preview lies in RDRAM, so
the cartridge bus and the card have nothing to do while it is scored. The first layer's attention
does not depend on the chosen word: its bands go to every landing but the first, which the
output layer uses as scratch memory. The queue then rests, its packets read but not used, until
the output layer has polled its rows and the next token starts.

N=2 also guesses the first layer's experts from the word's embedding (router_hint.py leaves
that layer out, because the queue is not open yet when its guess is due).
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
        if (from%VS_BLOCK+p->bytes>VS_BLOCK) from+=VS_BLOCK-from%VS_BLOCK;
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


def native(data):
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
    return edit(data, "extern bool vs_early_open(void);\n", "extern bool vs_early_open(void);\nextern void vs_first(void);\n")


def apply(unit, data, level):
    if unit.name == "native.c":
        return native(data)
    return core(data, level) if unit.name == "tinybrain.c" else data

# Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c
