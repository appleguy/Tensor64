"""The index of the model's bands in 4 bytes an entry instead of 24.

joint_wave_build.py --short-index swaps this into v8_lookup_generated.h while the guest is built.
An entry keeps its sector; size, shape and format are one of a few kinds. The bands of a layer
have fixed counts, so a band's place in the table follows from its name and needs no search.
"""
import re

BASE, LAYER = 308, 704
START = {1: 0, 2: 12, 3: 16, 4: 20, 5: 32, 6: 224, 7: 416}
BANDS = {5: 8, 6: 8, 7: 12}


def place(key):
    layer, role, expert, row = key >> 24, key >> 20 & 15, key >> 12 & 255, key & 4095
    if not role:
        return (key & 0xfffff) // 104
    return BASE + LAYER * layer + START[role] + expert * BANDS.get(role, 0) + row // 64


def compact(header):
    marker = "static const struct v8_entry v8_entries[] = {"
    if header.count(marker) != 1:
        raise ValueError("the band index moved")
    at = header.index(marker)
    end = header.index("};", at) + 2
    rows = [tuple(map(int, m)) for m in re.findall(r"^\{" + ",".join([r"(\d+)u"] * 7) + r"\},?$", header[at:end], re.M)]
    if [place(r[0]) for r in rows] != list(range(BASE + 12 * LAYER)):
        raise ValueError("the band index has another order")
    kinds = sorted({r[2:] for r in rows})
    if len(kinds) > 256 or max(r[1] for r in rows) >= 1 << 24:
        raise ValueError("the band index does not fit 32 bits an entry")
    table = ("static const uint32_t v8_sector[]={" + ",".join(f"{kinds.index(r[2:]) << 24 | r[1]:#x}u" for r in rows) + "};\n"
             "static const struct { uint32_t valid,padded; uint16_t cols,rows; uint8_t format; } v8_kind[]={"
             + ",".join("{%d,%d,%d,%d,%d}" % k for k in kinds) + "};")
    # Other build steps read the long table from this text.
    header = header[:at] + "#if 0\n" + header[at:end] + "\n#endif\n" + table + header[end:]
    begin = header.index(" uint32_t key=(layer<<24)|((unsigned)role<<20)|(expert<<12)|row_start;")
    stop = header.index("return 0;\n}", header.index("v8_entries[lo]; *out=", begin))
    return header[:begin] + """ static const uint16_t start[8]={0,0,12,16,20,32,224,416};
 const unsigned step=role==V8_HEAD ? 104u : 64u,bands=role==V8_HEAD ? 308u : role==V8_ATTN_K || role==V8_ATTN_V ? 4u :
     role==V8_GATE || role==V8_UP ? 8u : 12u;
 if(row_start%step || row_start/step>=bands) return -1;
 const uint32_t e=v8_sector[(role==V8_HEAD ? 0u : 308u+704u*layer+start[role]+expert*bands)+row_start/step];
 *out=(struct v8_band){e&0xffffffu,0,v8_kind[e>>24].cols,v8_kind[e>>24].rows,v8_kind[e>>24].valid,v8_kind[e>>24].padded,v8_kind[e>>24].format}; """ + header[stop:]

# Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c
