"""Put the whole-token queued reader (joint_wave_v8.inc) into the full-memory guest.

Applied to the finished native.c, after every other edit. Off unless the build
goes through joint_wave_build.py. The compiler drops the readers it replaces.
"""
from pathlib import Path
import re

import pi_spans
from mixed_direct_build import edit

HERE = Path(__file__).resolve().parent
TB = HERE.parent / "tinybrain"
PAGES = 57344, 55296      # two bands, as they were and packed (tight_bands.py)


def table(data, name):
    """The initializer list of a static unsigned array, as (match, values)."""
    found = re.findall(rf"static const \w+ {name}\[MRP_STORAGE\]=\{{([^}}]*)\}};", data)
    if len(found) != 1:
        raise ValueError(f"unexpected {name} table")
    return found[0], [int(v.strip().rstrip("u"), 0) for v in found[0].split(",")]


def page_slots(data, count=4):
    """Bytes of two bands, and the slots that become pages of four: the lowest rank of a layer, joined with the
    one before it, which lies right behind it in cartridge memory."""
    _, size = table(data, "mr_size")
    _, base = table(data, "mr_base")
    starts = re.search(r"static const uint32_t mr_start\[13\]=\{([^}]*)\};", data)
    starts = [int(v) for v in starts.group(1).split(",")]
    down = re.search(r"mf_down\[MRP_STORAGE\]=\{(.*?)\};", data).group(1)
    with_down = {int(v) for v in re.findall(r"\[(\d+)\]=", down)}
    last = [end - 1 for end in starts[1:]]
    for page in PAGES:
        slots = [s for s in last if size[s] == size[s - 1] == page and base[s - 1] == base[s] + page + 512
                 and not with_down & {s, s - 1}][:count]
        if len(slots) == count:
            return page, slots
    raise ValueError("no resident pairs to use as pages")


def read_order(order):
    """The card area of expert_order.py as C: where each layer's experts start."""
    first, step = [], []
    for group in order["expert_layers"]:
        roles, sectors, offset = group["roles"], 0, 0
        base = roles[group["packets"][0]["role"]]["first_lba"]
        for packet in group["packets"]:
            role = roles[packet["role"]]
            if (packet["offset"] != offset
                    or role["first_lba"] + packet["index"] * role["band_step"] != base + sectors):
                raise ValueError(f"layer {group['layer']}: the card area is not in read order")
            offset += role["padded_bytes"]
            sectors += role.get("card_bytes", role["padded_bytes"]) // order["sector_bytes"]
        if {role["expert_step"] for role in roles.values()} != {sectors}:
            raise ValueError(f"layer {group['layer']}: experts are not one run each")
        first.append(base)
        step.append(sectors)
    area = order["read_area"]
    lo, count = area["first_lba"], area["sectors"]
    if min(first) < lo or max(b + s * order["experts"] for b, s in zip(first, step)) > lo + count:
        raise ValueError("an expert lies outside the card area")
    return f"""#define T64_READ_ORDER 1
static const uint32_t vo_first[]={{{",".join(f"{v}u" for v in first)}}};
static const uint16_t vo_step[]={{{",".join(map(str, step))}}};
#define VQ_ADMITTED(lba,n) ((n) && (n)<=256u && (lba)>={lo}u && (lba)-{lo}u<={count}u-(n))
"""


FIT = 65536     # --fit-landings: 55,296, two Q4 bands, three of an expert's short ones or one V packet


SPAN = 1        # --spans N: neighbouring reads that may go in one transfer (pi_spans.py)
COUNT_JOINS = False     # --count-joins


def more_landings(data, count, heads):
    """`count` landings of 64 KB instead of the two of the older readers, used as one
    ring of bytes, and `heads` output blocks that stay in RDRAM."""
    data = edit(data, "static bool v8c_xp_landing(void *ram)\n", f"""#define VS_LANDINGS {count}u
#define VS_HEADS {heads}u
#define VS_FIT {FIT}u
{"" if FIT < 65536 else "#define VS_BYTES(n) (n)"}
/* Behind the unit's other data, so that nothing changes its RDRAM bank. */
struct vs_block {{ _Alignas(64) uint8_t bytes[VS_FIT]; }};
#if VS_LANDINGS>2
static struct vs_block vs_more[VS_LANDINGS-2] __attribute__((section(".bss.vs_more")));
#endif
#if VS_HEADS
static struct vs_block vs_heads[VS_HEADS] __attribute__((section(".bss.vs_more")));
#endif
static bool vs_landing(const void *ram,unsigned bytes);
static bool v8c_xp_landing(void *ram)
""")
    data = edit(data, "|| dst!=hp_second) && !jpk_landing(dst,n))", "|| (dst!=hp_second && !vs_landing(dst,n))) && !jpk_landing(dst,n))")
    data = edit(data, "    jvr_grants(grant,ram);\n",
                "    jvr_grants(grant,ram);\n    vs_op=ram;\n")
    data = edit(data, "    matched.rams=JVR_PI_RAMS;\n", "    matched.rams=1;                     /* aa_read tells it each packet's place */\n")
    return data


def patch(data, order=None, landings=2, heads=0, pages=4):
    data = more_landings(data, landings, heads)
    page, slots = page_slots(data, pages)
    text, length = table(data, "mf_length")
    bases, base = table(data, "mr_base")
    sizes, size = table(data, "mr_size")
    for slot in slots:
        if length[slot] != 2 or length[slot - 1] != 2:
            raise ValueError("a page slot must hold exactly one pair")
        length[slot] = length[slot - 1] = 0
        size[slot] = 2 * page
        base[slot - 1] = base[slot] + 2 * page + 256        # keeps an empty span with its own guards
        size[slot - 1] = 0
    for name, old, new in (("mr_base", bases, base), ("mr_size", sizes, size)):
        data = edit(data, f"{name}[MRP_STORAGE]={{{old}}}",
                    f"{name}[MRP_STORAGE]={{" + ",".join(f"{v:#x}u" for v in new) + "}")
    data = edit(data, "mf_length[MRP_STORAGE]={" + text + "}",
                "mf_length[MRP_STORAGE]={" + ",".join(map(str, length)) + "}")
    data = edit(data, "static bool aa_read(void *,const struct v8x_batch *,const struct v8x_op *,const void **);",
                f"""#define T64_WAVE_QUEUE 1
static const uint16_t vs_slots[]={{{",".join(map(str, slots))}}};
static void vs_begin(void);
static bool vs_running(void);
static struct v8a_ram *vs_op;
static bool vs_attention(unsigned,unsigned,unsigned);
static const void *vs_attention_read(void);
static void vs_attention_release(void);
static const void *vs_head_read(unsigned);
static void vs_head_release(void);
static void vs_head_end(void);
static const void *vs_read(unsigned,unsigned);
static void vs_release(void);
static void vs_end(void);
static void vs_close(void);
static void vs_report(unsigned);
static bool aa_read(void *,const struct v8x_batch *,const struct v8x_op *,const void **);""")
    data = edit(data, "    enum v8x_result rc=__real_v8x_execute(p,live,&matched,&wrapped,ctx);",
                """    vs_begin();
    enum v8x_result rc=__real_v8x_execute(p,live,&matched,&wrapped,ctx);
    if (rc!=V8X_OK) v8c_retain(&controller,178);
    vs_end();""")
    data = edit(data, "        if (!jv.kind) jvr_begin(batch);",
                """        if (T64_WAVE_QUEUE) {
            *payload=vs_op->addr=(void *)vs_read(batch->expert,ordinal);
            return true;
        }
        if (!jv.kind) jvr_begin(batch);""")
    # Every expert has a slot, so the replaced readers can go. That frees most of
    # the RDRAM this one takes.
    data = edit(data, "    jvr_close();\n    if (jvx_ready(batch->expert)) {",
                "    if (T64_WAVE_QUEUE) v8c_retain(&controller,240);\n"
                "    jvr_close();\n    if (jvx_ready(batch->expert)) {")
    data = edit(data, "    if (jv.kind==JV_RING) return jvr_step(a);",
                "    if (!T64_WAVE_QUEUE && jv.kind==JV_RING) return jvr_step(a);")
    data = edit(data, "        jvr_report(end-1);\n", "        if (!T64_WAVE_QUEUE) jvr_report(end-1);\n        vs_report(end-1);\n")
    data = edit(data, "    jc_release();\n    if (jv.kind==JV_RING) {",
                """    jc_release();
    if (T64_WAVE_QUEUE) { vs_release(); return true; }
    if (jv.kind==JV_RING) {""")
    data = edit(data, "    if (jv.kind==JV_RING) {\n        struct mrd_transfer packet;\n        unsigned ordinal=MRD_GATE_PACKETS+row/64u;",
                """    if (T64_WAVE_QUEUE) return vs_read(expert,MRD_GATE_PACKETS+row/64u);
    if (jv.kind==JV_RING) {
        struct mrd_transfer packet;
        unsigned ordinal=MRD_GATE_PACKETS+row/64u;""")
    data = edit(data, "void jv_down_release(void) { jc_release(); if (",
                "void jv_down_release(void) { jc_release(); if (T64_WAVE_QUEUE) vs_release(); else if (")
    data = edit(data, "    return mx_bypass_roll[layer].slots[ordinal];",
                "    return T64_WAVE_QUEUE ? 0u : mx_bypass_roll[layer].slots[ordinal];")
    # Attention and head of a decode token; the prompt keeps its own readers.
    data = edit(data, "    const struct jvt_visit *plan=&jvt_attention[layer][role];\n    if (plan->requests!=requests) v8c_retain(&controller,232);\n",
                "    const struct jvt_visit *plan=&jvt_attention[layer][role];\n    if (plan->requests!=requests) v8c_retain(&controller,232);\n"
                "    if (vs_attention(layer,role,requests)) return true;\n")
    data = edit(data, "const void *jva_read(unsigned request) { return",
                "const void *jva_read(unsigned request) { return vs_running() ? vs_attention_read() :")
    data = edit(data, "void jva_release(void) { jv_release(NULL); }",
                "void jva_release(void) { if (vs_running()) vs_attention_release(); else jv_release(NULL); }")
    data = edit(data, "    jv_begin(JV_HEAD,jg_head_two,JV_LEN(jg_head_two),HP_COUNT,JVD_RAMS);\n",
                "    if (!vs_running()) v8c_retain(&controller,232);\n")
    data = edit(data, "const void *hp_read(unsigned i) { return jv_read(NULL,i); }\nvoid hp_release(void) { jv_release(NULL); }\nvoid hp_close(void) {",
                "const void *hp_read(unsigned i) { return vs_head_read(i); }\nvoid hp_release(void) { vs_head_release(); }\nvoid hp_close(void) { vs_head_end();")
    data = edit(data, "static void jvs_boundary(void)\n{\n",
                """static void jvs_boundary(void)
{
    if (vs_running()) {                 /* the queue owns PI and LIST until the head is done */
        if (jv.kind || !MR_SP_JOINED) v8c_retain(&controller,232);
        return;
    }
""")
    data = edit(data, "        v8c_roll.serial_sectors || v8c_roll.posted!=v8c_roll.joined ||\n        controller.armed",
                "        v8c_roll.serial_sectors || (vs_running() ? chunks!=0 : v8c_roll.posted!=v8c_roll.joined) ||\n        controller.armed")
    data = edit(data, "void mr_finish_wave(void)\n", "static bool vs_running(void);\nvoid mr_finish_wave(void)\n")
    data = edit(data, "            mr_wave.released[i]!=(needed ? MR_COMPLETE : 0)) v8c_retain(&controller,178);\n        mr_guard(",
                "            mr_wave.released[i]!=(needed ? MR_COMPLETE : 0)) v8c_retain(&controller,178);\n        if (!vs_running()) mr_guard(")
    data = edit(data, "        if (v8c_roll.owner) jvs_finish();",
                "        vs_close();\n        if (v8c_roll.owner) jvs_finish();")
    return edit(data, "static void sc_report(unsigned end)\n",
                (read_order(order) if order else "") + queue_header() + edit((HERE / "joint_wave_v8.inc").read_text(), "VS_PAGE=57344,", f"VS_PAGE={page},")
                + "\nstatic void sc_report(unsigned end)\n")


def queue_header():
    text = (TB / "v8_image_c_queue.h").read_text()
    text = pi_spans.apply(text, SPAN) if SPAN > 1 else text
    return pi_spans.count(text) if SPAN > 1 and COUNT_JOINS else text


def apply(unit, data, order=None, landings=2, heads=0, pages=4):
    return patch(data, order, landings, heads, pages) if unit.name == "native.c" else data

# Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c
