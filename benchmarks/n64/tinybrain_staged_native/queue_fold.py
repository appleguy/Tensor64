"""Read Q4 bands with integer scales and sum them on the RSP.

joint_wave_build.py applies this when the --read-order description was written by
expert_order.py --fold. Two parts: the kernel of q4_fold.c takes the place of the
strip in IMEM page 8, which has the same size, and every card read of a Q4 band goes
to the folded copy. The planned guest keeps its own sector numbers and the change
is made where a read is posted, so its checks and tables stay as they are.
"""
from pathlib import Path

import joint_imem_v8 as imem
import linked_pages_v8 as pages
import q4_words
from expert_order import ATTENTION, Q4_FOLD
from mixed_direct_build import edit

KERNEL = Path(__file__).resolve().parent.parent / "tinybrain_packed_kernels"
IMAGE = ("tinybrain-packed-q4-fold-20261230/obj/q4_fold.bin",
         "fe69835b98b293b2a1fc782a07d4d1d6a8b7992092e394157fbeb2efa0d994ee")


def folded(order):
    return bool(order and order["read_area"]["fold"])


def prepare(remote, folder, sdk):
    imem.assemble_payload(remote, folder, sdk, "q4s_payload", q4_words.microcode(fold=True), IMAGE[1])


def verify(original):
    """The linked-page check, told which image page 8 holds now."""
    def check(binding, remote, folder, target):
        old = pages.Q4S_ARTIFACTS[binding.q4s_backing]
        if binding.q4s_zhash != old[1]:
            raise ValueError("the plan does not name its Q4 image")

        def told(*args, data=None, **kwargs):
            if data is not None:
                for a, b in zip(old, IMAGE):
                    if a not in data:
                        raise ValueError("the linked-page check moved")
                    data = data.replace(a, b)
            return remote(*args, data=data, **kwargs)
        return original(binding, told, folder, target)
    return check


def moves(old, new):
    """Rows {first, end, sectors, bands, to, group step, band step} for each folded matrix."""
    size, rows = old["sector_bytes"], []
    for a, b, g, h in zip(old["attention"], new["attention"], old["expert_layers"],
                          new["expert_layers"], strict=True):
        pairs = [(a[r], b[r], 1) for r in ATTENTION]
        pairs += [(g["roles"][r], h["roles"][r], old["experts"]) for r in g["roles"]]
        for was, now, groups in pairs:
            # V keeps its original geometry. Redirect its four LBAs per layer too.
            if now["format"] != Q4_FOLD and not (new["read_area"].get("v12") and now is b["v"]):
                continue
            n, bands = was["padded_bytes"] // size, was["bands"]
            if was.get("band_step", n) != n or was.get("expert_step", bands * n) != bands * n:
                raise ValueError("the packed image is not in matrix order")
            rows.append((was["first_lba"], was["first_lba"] + groups * bands * n, n, bands,
                         now["first_lba"], now.get("expert_step", 0), now.get("band_step", n)))
    rows.sort()
    if any(a[1] > b[0] for a, b in zip(rows, rows[1:])):
        raise ValueError("folded matrices overlap")
    return rows


def native(data, old, new):
    rows = moves(old, new)
    data = edit(data, "static inline void v8c_roll_post(struct v8_image_c *c,uint32_t lba,uint32_t sectors,\n"
                "                                 uint32_t source,bool hint)\n{\n",
                f"""static const struct {{
    uint32_t first,end;
    uint16_t sectors,bands;
    uint32_t to;
    uint16_t group,band;
}} vf_moves[{len(rows)}]={{
""" + "".join("    {" + ",".join(f"{v}u" for v in row) + "},\n" for row in rows) + f"""}};

/* Q4 bands of the packed image have a copy with integer scales. */
static uint32_t vf_card(struct v8_image_c *c,uint32_t lba,uint32_t sectors)
{{
    if (lba>={new['read_area']['first_lba']}u) return lba;
    for (unsigned i=0;i<{len(rows)}u && lba+sectors>vf_moves[i].first;i++) {{
        if (lba>=vf_moves[i].end) continue;
        uint32_t at=(lba-vf_moves[i].first)/vf_moves[i].sectors;
        if (lba!=vf_moves[i].first+at*vf_moves[i].sectors || sectors!=vf_moves[i].sectors)
            v8c_retain(c,246);
        return vf_moves[i].to+at/vf_moves[i].bands*vf_moves[i].group+at%vf_moves[i].bands*vf_moves[i].band;
    }}
    return lba;
}}

static inline void v8c_roll_post(struct v8_image_c *c,uint32_t lba,uint32_t sectors,
                                 uint32_t source,bool hint)
{{
    lba=vf_card(c,lba,sectors);
""")
    # The CPU does not read a folded packet, so none of its lines are in the cache.
    return edit(data, "    for (unsigned tile=0;tile<s->tiles;tile++)\n        for (unsigned j=s->offset;j<s->stride;j+=16) SC_LINE(ram+tile*s->stride+j);\n",
                "    for (unsigned tile=0;s->offset!=1152u && tile<s->tiles;tile++)\n        for (unsigned j=s->offset;j<s->stride;j+=16) SC_LINE(ram+tile*s->stride+j);\n")


def kernels(data):
    text = (KERNEL / "q4_fold.c").read_text().split('#include "q4_fold.h"\n', 1)[1]
    text = edit(text, "extern const uint8_t tb_pk_q4f_start_code[], tb_pk_q4f_end_code[];\n"
                "enum { CODE_Q4F=CODE_Q4S+1, Q4F_ALPHA=0xfb0 };\n", "enum { Q4F_ALPHA=0xfb0 };\n")
    begin = text.index("    if (!wait_sp(SP_STATUS_HALTED|DMA_MASK,SP_STATUS_HALTED)) goto fault;\n")
    end = text.index("    /* No line of the return")
    text = text[:begin] + "    if (!q4s_load(sp)) goto fault;\n" + text[end:]
    data = edit(data, "    return q4s_run(sp,input,packet,bytes,rows,out,false);\n",
                "    return TB_PK_Q4F_SLOTS ? tb_pk_project_q4_fold(sp,input,packet,bytes,rows,out) :\n"
                "                             q4s_run(sp,input,packet,bytes,rows,out,false);\n")
    header = (KERNEL / "q4_fold.h").read_text().replace('#include "packed_kernels.h"\n', "")
    return edit(data, "bool tb_pk_project_q4_strip(struct tb_pk_sp *sp, const struct tb_pk_input *input,\n"
                "                            const void *packet, size_t bytes, unsigned rows, float *out)\n{\n",
                header + text + "\nbool tb_pk_project_q4_strip(struct tb_pk_sp *sp, const struct tb_pk_input *input,\n"
                "                            const void *packet, size_t bytes, unsigned rows, float *out)\n{\n")


def apply(unit, data, old, new):
    if unit.name == "native.c":
        return native(data, old, new)
    return kernels(data) if unit.name == "packed_kernels.c" else data

# Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c
