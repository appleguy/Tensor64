"""--rows-early: the output layer's rows go from the card straight to their place in cartridge
memory, behind the experts of the first token, while the RSP works. pv_fetch() reads what is
left. Without it the first token ends with a pass over all rows through RDRAM (about 1 s)."""
from mixed_direct_build import edit
import re

PER_BATCH = 2       # card reads of 64 KB behind each expert


def native(data, lba, sectors):
    data, found = re.subn(r"(#define VQ_ADMITTED\(lba,n\) )(\(.*\))\n",
                          lambda m: f"{m[1]}(((n) && (n)<=128u && (lba)>={lba}u && (lba)-{lba}u<={sectors}u-(n)) || {m[2]})\n", data)
    if found != 1:
        raise ValueError("the queue's card range moved")
    data = edit(data, "/* Append as much as is known and the queue has room for. */\nstatic void vs_fill(void)\n{\n", f"""/* Nothing else uses the rows' place in cartridge memory, so these reads wait for no packet. */
static unsigned er_next;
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
    data = edit(data, "        if ((vs.band+=n)==MRD_PACKETS) { vs.band=0; ++vs.batch; }\n        vq_poll();\n",
                "        if ((vs.band+=n)==MRD_PACKETS) {\n            vs.band=0;\n            ++vs.batch;\n"
                f"            if (rh.phase==1) for (unsigned i=0;i<{PER_BATCH}u && er_more();++i) {{}}\n        }}\n        vq_poll();\n")
    data = edit(data, "    vs.tail=vq.pi_put;                  /* vs_pi() would find these packets' places overwritten */\n    vs_stop();\n",
                """    vs.tail=vq.pi_put;                  /* vs_pi() would find these packets' places overwritten */
    const unsigned early=er_next;
    while (er_next!=RH_N) if (!er_more()) vq_poll();
    vs_stop();
    debugf("TBDS,ROWS,early=%u\\n",early);
    if (rh.filled || rh.visited) v8c_retain(&controller,232);
    rh.filled=HP_COUNT;
""")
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
