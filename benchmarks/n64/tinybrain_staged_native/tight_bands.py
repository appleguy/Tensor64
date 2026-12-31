"""Q4 bands of 27,648 bytes instead of 28,416 (28,672 on the card), the same numbers.

joint_wave_build.py applies this when the --read-order description was written by
expert_order.py --tight. The guest keeps the old sizes wherever a size names a band: its
plans, places in RDRAM and checks do not change. What shrinks is what moves: card reads and
bus transfers. An expert's bands stand together on the card, so in cartridge memory they
stand together too, from the start of the expert's place. A layout may also cut the places
to the new sizes (its placement says "tight"); the reader finds that in the places' sizes.
"""
from pathlib import Path

from joint_wave_v8 import table
from mixed_direct_build import edit

KERNEL = Path(__file__).resolve().parent.parent / "tinybrain_packed_kernels"
CARD = {28672: 27648, 18944: 18432}

PLACE = """
/* What a band takes on the card and the bus, and where it starts in its expert (tight_bands.py). */
static inline uint32_t vt_bytes(uint32_t padded)
{
    return padded==28672u ? 27648u : padded==18944u ? 18432u : padded;
}
static inline uint32_t vt_offset(const struct mrd_transfer *p)
{
    return p->offset<16u*28672u ? p->offset/28672u*27648u :
           16u*27648u+(p->offset-16u*28672u)/p->padded*vt_bytes(p->padded);
}

"""


def tight(order):
    return bool(order and order["read_area"].get("tight"))


def native(data):
    where = "static bool mr_slot_source(unsigned slot,const struct mrd_transfer *packet,unsigned *address)\n"
    data = edit(data, where, PLACE + where)
    if max(table(data, "mr_size")[1]) == 16 * CARD[28672]:
        data = edit(data, "mrp_source(slot,packet->offset,packet->padded,address)",
                    "mrp_source(slot,vt_offset(packet),vt_bytes(packet->padded),address)")
        data = edit(data, "!mrp_source(s,packet.offset,packet.padded,&expected)",
                    "!mrp_source(s,vt_offset(&packet),vt_bytes(packet.padded),&expected)")
        data = edit(data, "|| p->padded!=mf_down[slot].size)", "|| vt_bytes(p->padded)!=mf_down[slot].size)")
        data = edit(data, "if (p->padded!=mf_down[slot].size)", "if (vt_bytes(p->padded)!=mf_down[slot].size)")
    else:
        data = edit(data, "        if (!mr_slot_source(slot,p,&source)) v8c_retain(&controller,240);\n",
                    "        if (!mr_slot_source(slot,p,&source)) v8c_retain(&controller,240);\n"
                    "        source-=p->offset-vt_offset(p);\n")
    data = edit(data, "expert*vo_step[vs.layer]+p->offset/512u;", "expert*vo_step[vs.layer]+vt_offset(p)/512u;")
    data = edit(data, "source=home,bytes=p[0].padded,ready=0;", "source=home,bytes=vt_bytes(p[0].padded),ready=0;")
    data = edit(data, "bytes+p[n].padded>room ||", "bytes+vt_bytes(p[n].padded)>room ||")
    data = edit(data, "                bytes+=p[n].padded;\n", "                bytes+=vt_bytes(p[n].padded);\n")
    data = edit(data, "            source+=p[i].padded;\n", "            source+=vt_bytes(p[i].padded);\n")
    data = edit(data, "bytes==28672u ? 28416u : bytes==27136u ? 26880u : bytes,ready,vs.tail)",
                "bytes==27136u ? 26880u : vt_bytes(bytes),ready,vs.tail)")
    if "#define VS_FIT 55296u" in data:         # --fit-landings
        data = edit(data, "static bool vs_pi(uint32_t source,", "#define VS_BYTES(n) ((n)==27136u ? 26880u : vt_bytes(n))\nstatic bool vs_pi(uint32_t source,")
    return data.replace("VL_BAND=28416", "VL_BAND=27648")


BANDS = {8: "q4_band_words.inc", 5: "q4_band5_words.inc", 2: "q4_band2_words.inc", "fast": "q4_band5b_words.inc"}


def kernels(data, words="q4_tight_words.inc"):
    data = edit(data, "    [8] = {tb_pk_q4s_start,tb_pk_q4s_end,0x1000u,1376u,q4_constants,sizeof q4_constants,0xfa0u},",
                "    [8] = {(const uint8_t *)qt_code,(const uint8_t *)qt_code+sizeof qt_code,0x1000u,sizeof qt_code,\n"
                "           qt_constants,sizeof qt_constants,0xfa0u},")
    # The second eight lie over the alphas, which every band writes after a load.
    page = "static const _Alignas(16) uint16_t q4_constants[8] = "
    return edit(data, page, (KERNEL / words).read_text() +
                "static const _Alignas(16) uint16_t qt_constants[16]={0x780,2048,0x3f00,0x4000,0x1000,0x400,0x100,0x40,\n"
                "                                                     0,0,0,0,16,4,1,0x0f0f};\n" + page)


def apply(unit, data, band_loop=False):
    """band_loop: --band-loop, the band as one software pipeline (q4_band*.S), same sums."""
    if unit.name == "native.c":
        return native(data)
    return kernels(data, BANDS[band_loop] if band_loop else "q4_tight_words.inc") if unit.name == "packed_kernels.c" else data

# Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c
