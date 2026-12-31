"""--rows-early: the output layer's rows go from the card straight to their place in cartridge
memory while the RSP works on the first token: the queue makes one of these reads whenever the
next expert read must wait for its page. pv_fetch() reads what is left. Without it the first token ends with a pass over all rows through RDRAM (about 1 s)."""
from mixed_direct_build import edit
import re

def native(data, lba, sectors):
    data, found = re.subn(r"(#define VQ_ADMITTED\(lba,n\) )(\(.*\))\n",
                          lambda m: f"{m[1]}(((n) && (n)<=128u && (lba)>={lba}u && (lba)-{lba}u<={sectors}u-(n)) || {m[2]})\n", data)
    if found != 1:
        raise ValueError("the queue's card range moved")
    data = edit(data, "/* Append as much as is known and the queue has room for. */\nstatic void vs_fill(void)\n{\n", f"""/* Nothing else uses the rows' place in cartridge memory, so these reads wait for no packet. */
static unsigned er_next,er_early;
static bool er_filler(struct vq_sd_item *s)
{{
    unsigned n={sectors}u-er_next;
    if (!n || rh.phase!=1) return false;
    if (n>128u) n=128u;
    *s=(struct vq_sd_item){{{lba}u+er_next,RH_CART+er_next*512u,0,(uint16_t)n}};
    er_next+=n;
    return true;
}}
/* The filler runs with the PI interrupt masked, so this may only follow a finished prompt. */
static bool er_more(void)
{{
    unsigned n={sectors}u-er_next;
    if (!n || vq.sd_put-vq.sd_posted>=VQ_SLOTS-VS_JOIN) return false;
    if (n>128u) n=128u;
    if (!vq_sd({lba}u+er_next,n,RH_CART+er_next*512u,0)) return false;
    er_next+=n;
    return true;
}}

/* Append as much as is known and the queue has room for. */
static void vs_fill(void)
{{
""")
    data = edit(data, "    vs.tail=vq.pi_put;                  /* vs_pi() would find these packets' places overwritten */\n    vs_stop();\n",
                """    vs.tail=vq.pi_put;                  /* vs_pi() would find these packets' places overwritten */
    vq_drain();
    er_early=er_next;
    vq_resume();
    while (er_next!=RH_N) if (!er_more()) vq_poll();
    vs_stop();
    if (rh.filled || rh.visited) v8c_retain(&controller,232);
    rh.filled=HP_COUNT;
""")
    data = edit(data, '    debugf(TAG ",MEDIA,build=" BUILD ', '    debugf("TBDS,ROWS,early=%u\\n",er_early);\n    debugf(TAG ",MEDIA,build=" BUILD ')
    data = edit(data, "#define VQ_ADMITTED(lba,n) ", "#define VQ_FILLER er_filler\n#define VQ_ADMITTED(lba,n) ")
    return edit(data, "rh.visited!=(i==2 ? 308u : 0u)", "rh.visited")


def core(data):
    begin = "        /* The first token's pass over the card fills the cartridge copy of the rows. */\n"
    end = "        pv_fetch();\n"
    if data.count(begin) != 1 or data.count(end) != 1:
        raise ValueError("the first token's pass moved")
    return data[:data.index(begin)] + data[data.index(end):]


def apply(unit, data, lba):
    import preview_head
    if unit.name == "native.c":
        return native(data, lba, preview_head.ROW_SECTORS)
    return core(data) if unit.name == "tinybrain.c" else data

# Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c
