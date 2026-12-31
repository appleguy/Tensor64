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


def gaps(data, lba, only, stream):
    """--rows-gaps: while the RSP projects Q and works on attention the queue is stopped and the
    card has nothing to do. A batch of the same reads goes out when the queue stops, as many as
    fitted into the same gap of the layer before. The next reader first waits for their end.
    The part of the preview that stays in cartridge memory follows the rows on the card and is read
    the same way. With 2 the queue itself makes no such read."""
    import preview_head
    import stream_head
    rows, stream_cart = preview_head.ROW_SECTORS, stream[1]
    end = rows+stream[0]*stream_head.PACKET//512
    data = "struct v8_image_c;\nstatic void er_join(struct v8_image_c *);\nstatic _Bool er_open(void);\n"+data
    # The end of a wave comes here too: the batch may still run then.
    data = edit(data, "static void jvs_boundary(void)\n{\n", """static void jvs_boundary(void)
{
    if (er_open()) {
        if (jv.kind || !MR_SP_JOINED) v8c_retain(&controller,232);
        return;
    }
""")
    for name in ("static void jvs_capture(unsigned i)", "static void jvs_finish(void)"):
        data = edit(data, name+"\n{\n    jvs_boundary();\n", name+"\n{\n    er_join(&controller);\n    jvs_boundary();\n")
    data = edit(data, "    unsigned layer=mr_wave.layer;\n    jvs_boundary();\n", "    unsigned layer=mr_wave.layer;\n    er_join(&controller);\n    jvs_boundary();\n")
    data = edit(data, "void jn_transport_grant(void *ctx,uint32_t lba,uint32_t sectors,void *ram)\n{\n",
                "void jn_transport_grant(void *ctx,uint32_t lba,uint32_t sectors,void *ram)\n{\n    er_join(&controller);\n")
    # A matrix already in memory needs no card: it does not end the batch.
    data = edit(data, "(vs_running() ? chunks!=0 :", "(vs_running() || er_open() ? chunks!=0 :")
    data = edit(data, "    jvs_boundary();\n    if (!vs.open) {\n", "    er_join(c);\n    jvs_boundary();\n    if (!vs.open) {\n")
    data = data.replace("    vq_resume();\n", "    er_join(&controller);\n    vq_resume();\n")
    data = edit(data, "    hp_abort();\n    if (!v8c_roll.owner || v8c_ahead_pending()) v8c_retain(c,232);\n",
                "    hp_abort();\n    er_join(c);\n    if (!v8c_roll.owner || v8c_ahead_pending()) v8c_retain(c,232);\n")
    data = edit(data, f"(lba)-{lba}u<={rows}u-(n)", f"(lba)-{lba}u<={end}u-(n)")
    data = edit(data, f"""    unsigned n={rows}u-er_next;
    if (!n || rh.phase!=1) return false;
    if (n>128u) n=128u;
    *s=(struct vq_sd_item){{{lba}u+er_next,RH_CART+er_next*512u,0,(uint16_t)n}};
""", f"""    unsigned n=er_size();
    if ({"true || " if only else ""}!n || rh.phase!=1) return false;
    *s=(struct vq_sd_item){{{lba}u+er_next,er_place(),0,(uint16_t)n}};
""")
    data = edit(data, f"""    unsigned n={rows}u-er_next;
    if (!n || vq.sd_put-vq.sd_posted>=VQ_SLOTS-VS_JOIN) return false;
    if (n>128u) n=128u;
    if (!vq_sd({lba}u+er_next,n,RH_CART+er_next*512u,0)) return false;
""", f"""    unsigned n=er_size();
    if (!n || vq.sd_put-vq.sd_posted>=VQ_SLOTS-16u) return false;     /* pv_fetch() adds up to nine */
    if (!vq_sd({lba}u+er_next,n,er_place(),0)) return false;
""")
    data = edit(data, "static bool er_filler(struct vq_sd_item *s)\n", f"""/* Rows first, then the preview's packets. No read crosses from one place to the other. */
static unsigned er_size(void)
{{
    unsigned n=(er_next<{rows}u ? {rows}u : {end}u)-er_next;
    return n>128u ? 128u : n;
}}
static uint32_t er_place(void)
{{
    return er_next<{rows}u ? RH_CART+er_next*512u : {stream_cart:#x}u+(er_next-{rows}u)*512u;
}}
static struct {{ uint32_t since; unsigned k,made; uint8_t fit[8]; bool open; }} er_gap={{.fit={{4,4,4,4,4,4,4,4}}}};
static unsigned er_total,er_waited;
static _Bool er_open(void) {{ return er_gap.open; }}
/* The queue has stopped. */
static void er_burst(void)
{{
    struct v8_image_c *c=&controller;
    if (rh.phase!=1 || !er_size()) return;
    if (er_gap.open) v8c_retain(c,242);
    if (er_gap.k<7) ++er_gap.k;         /* which gap of the layer */
    er_gap.since=v8c_clock();
    er_gap.made=0;
    for (unsigned n;er_gap.made<er_gap.fit[er_gap.k] && (n=er_size());er_next+=n,++er_gap.made)
        v8c_roll_post(c,{lba}u+er_next,n,er_place(),true);
    er_total+=er_gap.made;
    er_gap.open=true;
}}
/* Before anybody else uses the card. */
static void er_join(struct v8_image_c *c)
{{
    if (!er_gap.open) return;
    er_gap.open=false;
    uint32_t t=v8c_clock(),fit=(t-er_gap.since)/TICKS_FROM_US(1700);
    er_gap.fit[er_gap.k]=fit>40u ? 40u : fit;
    if (!er_gap.made) return;
    v8c_roll_observe(c,v8c_roll.posted,true);
    er_waited+=v8c_clock()-t;
    c->calls+=er_gap.made;
    c->armed+=er_gap.made;
    c->restored+=er_gap.made;
    v8c_roll.joined=v8c_roll.posted;
}}
static bool er_filler(struct vq_sd_item *s)
""")
    data = edit(data, "    vs.live=false;\n    if (!vs.token) vs_stop();\n", "    vs.live=false;\n    er_gap.k=0;\n    if (!vs.token) vs_stop();\n")
    head = data.index("static void vs_stop(void)\n{\n")
    tail = data.index("\n}\n", head)
    data = data[:tail]+"\n    er_burst();"+data[tail:]
    data, found = re.subn(r"    for \(uint32_t at=0;at<\d+u;\) \{\n        uint32_t n=\d+u-at;\n        if \(n>VS_PAGE\) n=VS_PAGE;\n        if \(vq_sd\(\d+u\+at/512u,n/512u,0x[0-9a-f]+u\+at,0\)\) at\+=n;\n        vq_poll\(\);\n    \}\n",
                          "    er_early=er_next;\n    while (er_size()) if (!er_more()) vq_poll();\n", data)
    if found != 1:
        raise ValueError("the preview's cartridge part moved")
    data = edit(data, "    er_early=er_next;\n    er_join(&controller);\n    vq_resume();\n    while (er_next!=RH_N) if (!er_more()) vq_poll();\n", f"    vq_resume();\n    if (er_next!={end}u) v8c_retain(&controller,232);\n")
    return edit(data, 'debugf("TBDS,ROWS,early=%u\\n",er_early);', f'debugf("TBDS,ROWS,early=%u,of={end},gaps=%u,wait=%u,fit=%u/%u/%u/%u/%u/%u/%u\\n",er_early,er_total,er_waited,er_gap.fit[1],er_gap.fit[2],er_gap.fit[3],er_gap.fit[4],er_gap.fit[5],er_gap.fit[6],er_gap.fit[7]);')

# Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c
