"""The output layer in two steps: the top two bits of all rows, then the best 32 in full.

joint_wave_build.py --top-bits LBA reads the output layer from the card file at LBA, made
from the published GGUF by

    top_bits_head.py Q4_K_M.gguf OUT.bin

Shortlist and exact rescoring as in SVD-softmax (Shim et al., NeurIPS 2017), with bit
planes of the shipped weights in place of a low-rank view, so no weight changes.

The file takes the place of the packed Q6 rows on the card and in cartridge memory and has
their size, 39,385 sectors:
  125 packets of 62,976 bytes: 16 blocks of 16 rows, as top_bits.S reads them (pack_top);
  the low four bits of every weight, 384 bytes a row, first column in the low half;
  one bit a row factor of every eighth row, the only low bit those have (see pack_top).
A row factor is stored as 2^27 times its value, which is exact for all of them.
"""
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
KERNEL = HERE.parent / "tinybrain_packed_kernels"
ROWS, SECTORS, PACKETS, BYTES, BLOCK = 32000, 39385, 125, 62976, 3936
RH_LBA = 15668224 + 468224 + 1505       # checked against the guest's own value in native()


def split(blocks):
    """GGUF Q6_K blocks (96000, 210) -> low bits, top bits (rows, 768), scales (rows, 48), factors (rows, 3)."""
    low, top = blocks[:, :128].reshape(-1, 2, 64), blocks[:, 128:192].reshape(-1, 2, 32)
    half = np.frombuffer(blocks[:, 208:].tobytes(), "<f2").astype(np.float64) * 2**27
    m = half.astype(np.int64)
    if (m != half).any() or np.abs(m).max() > 32767:
        raise ValueError("a row factor is not exact in 16 bits")
    m = m.reshape(-1, 3)
    return (np.concatenate([low & 15, low >> 4], 2).reshape(-1, 768),
            np.concatenate([top >> s & 3 for s in (0, 2, 4, 6)], 2).reshape(-1, 768),
            blocks[:, 192:208].reshape(-1, 48), m)


def pack_top(top, scale, m):
    """Blocks of 16 rows (n, 16, ...) -> (n, 3936) bytes: six tiles of 128 columns.

    A tile has 512 bytes of weights, 16 of row factors, 128 of scales. Four columns of
    16 rows are 16 bytes, shifted by half a byte: rows 8-15 fill the high halves of bytes
    0-15 and rows 0-7 the low halves of bytes 1-16. Rows 8-15 have odd columns less 2,
    as two's complement. The last low half shares its byte with the eighth row factor,
    whose low four bits are lost; they are 0 or 8.
    """
    n = len(top)
    top = top.astype(np.uint8).copy()
    top[:, 8:, 1::2] ^= 2
    out = np.zeros((n, 6, 656), np.uint8)
    for t in range(6):
        w = top[:, :, 128 * t:128 * t + 128].reshape(n, 16, 32, 4)
        pair = w[..., 0::2] | w[..., 1::2] << 2             # (n, row, group, half)
        line = np.zeros((n, 513), np.uint8)
        at = 16 * np.arange(32)
        for i in range(8):
            line[:, at + 2 * i] |= pair[:, 8 + i, :, 0] << 4
            line[:, at + 2 * i + 1] |= pair[:, i, :, 0] | pair[:, 8 + i, :, 1] << 4
            line[:, at + 2 * i + 2] |= pair[:, i, :, 1]
        factor = m[:, 8 * (t % 2):8 * (t % 2) + 8, t // 2] & 0xffff
        out[:, t, :513] = line
        out[:, t, 512] |= (factor[:, 7] & 0xf0).astype(np.uint8)
        out[:, t, 513:528:2] = factor >> 8
        out[:, t, 514:528:2] = factor[:, :7] & 255
        out[:, t, 528:] = scale[:, :, 8 * t:8 * t + 8].transpose(0, 2, 1).reshape(n, 128)
    return out.reshape(n, BLOCK)


def pack(blocks):
    low, top, scale, m = split(blocks)
    signs = np.packbits((m[7::8].reshape(-1) >> 3 & 1).astype(np.uint8), bitorder="little")
    return (pack_top(top.reshape(-1, 16, 768), scale.reshape(-1, 16, 48), m.reshape(-1, 16, 3)),
            low[:, 0::2] | low[:, 1::2] << 4, signs)


def write(gguf, out):
    from gguf import GGUFReader
    table = {t.name: t for t in GGUFReader(gguf).tensors}["token_embd.weight"]
    top, low, signs = pack(np.array(table.data, np.uint8).reshape(-1, 210))
    data = top.tobytes() + low.tobytes() + signs.tobytes()
    if len(top) != PACKETS * 16 or len(low) != ROWS or len(data) > SECTORS * 512:
        raise ValueError("unexpected table")
    Path(out).write_bytes(data.ljust(SECTORS * 512, b"\0"))


def words():
    """The assembled top_bits.S, checked in because the build has no step for one more RSP object."""
    return (KERNEL / "top_bits_words.inc").read_text()


KEYS = """
/* The output layer's first pass, in the place of the packed Q6 rows. */
enum { TH_COUNT=125, TH_BYTES=62976 };
static const struct jvt_packet th_keys[TH_COUNT]={
%s
};
""" % "\n".join(f"    {{{RH_LBA + 123 * i}u,{0x10800800 + BYTES * i:#x}u,{BYTES}u}}," for i in range(PACKETS))

FETCH = """
/* Polled PI reads of the output layer in cartridge memory, before or after the queue's
 * token. */
void hp_fetch(void *ram,unsigned offset,unsigned bytes)
{
    struct v8_image_c *c=&controller;
    if (vs.token || (offset&1u) || offset+bytes>RH_N*512u || !v8c_landing(ram,bytes) ||
        v8c_tuple()!=V8C_BOOT) v8c_retain(c,231);
    data_cache_hit_writeback_invalidate(ram,bytes);
    v8c_idle(c);
    v8c_tune(V8C_PWD0);
    dma_read_raw_async(ram,RH_CART+offset,bytes);
}
void hp_fetched(void)
{
    v8c_idle(&controller);
    *PI_STATUS=2;
    MEMORY_BARRIER();
    v8c_tune(V8C_BOOT);
}
const void *hp_resident(unsigned i) { return vs_head_ready ? vs_head_home(i) : NULL; }
"""


def native(data, lba):
    from mixed_direct_build import edit
    data = edit(data, "#define VS_HEADS ", "#define T64_TOP_BITS 1\n#define VS_HEADS ")
    data = edit(data, "static uint32_t vf_card(struct v8_image_c *c,uint32_t lba,uint32_t sectors)\n{\n",
                "static uint32_t vf_card(struct v8_image_c *c,uint32_t lba,uint32_t sectors)\n{\n"
                f"    if (lba-{RH_LBA}u<{SECTORS}u) return lba-{RH_LBA}u+{lba}u;\n")
    data = edit(data, "    {65536,1680,1664,39,512},\n", "    {65536,1680,1664,39,512},\n    {62976,1184,1152,24,512},     /* the CPU reads none of it */\n")
    data = edit(data, "static unsigned sc_uses[JP_PHASES+1][2][7];", "static unsigned sc_uses[JP_PHASES+1][2][8];")
    data = edit(data, "    for (;next<7;next++)\n", "    for (;next<8;next++)\n")
    data = edit(data, "    if (next==7) v8c_retain(&controller,233);", "    if (next==8) v8c_retain(&controller,233);")
    data = edit(data, "           (owner==9 && (bytes==65536 || bytes==45568));",
                "           (owner==9 && (bytes==65536 || bytes==45568 || bytes==62976));")
    data = edit(data, "enum { VS_BLOCK=65536, VS_RING=", KEYS + f"_Static_assert(RH_LBA=={RH_LBA} && RH_N=={SECTORS} && RH_CART==0x10800800u"
                " && TH_BYTES<=65536, \"output layer\");\nenum { VS_BLOCK=65536, VS_RING=")
    data = edit(data, "enum { VS_HEAD_STEP=HP_COUNT/VS_HEADS };", "enum { VS_HEAD_STEP=(TH_COUNT+VS_HEADS-1)/VS_HEADS };")
    data = edit(data, "jvt_head_keys+(vs.dense-RQ_BANDS);", "th_keys+(vs.dense-RQ_BANDS);")
    data = edit(data, "RQ_BANDS/MRP_LAYERS : HP_COUNT;", "RQ_BANDS/MRP_LAYERS : TH_COUNT;")
    data = edit(data, "    if (i!=rh.visited || i>=HP_COUNT || owner!=9) v8c_retain(&controller,243);\n    rh_publish(true,jvt_head_keys[i].bytes);",
                "    if (i!=rh.visited || i>=TH_COUNT || owner!=9) v8c_retain(&controller,243);\n    rh_publish(true,th_keys[i].bytes);")
    data = edit(data, "    return vs_dense(jvt_head_keys+i,home);", "    return vs_dense(th_keys+i,home);")
    data = edit(data, "    vs_give(jvt_head_keys[i].bytes);", "    vs_give(th_keys[i].bytes);")
    data = edit(data, "vs.dense!=RQ_BANDS+HP_COUNT ||\n        rq.visited!=RQ_BANDS || rh.visited!=HP_COUNT)",
                "vs.dense!=RQ_BANDS+TH_COUNT ||\n        rq.visited!=RQ_BANDS || rh.visited!=TH_COUNT)")
    data = edit(data, "if (jv.kind || rh.visited!=HP_COUNT) v8c_retain(&controller,232); }",
                "if (jv.kind || rh.visited!=125) v8c_retain(&controller,232); }")
    data = edit(data, "rh.visited!=(i==1 ? 0u : 308u)", "rh.visited!=(i==1 ? 0u : i==2 ? 308u : TH_COUNT)")
    data = edit(data, "\n/* The token's last packet is used. */\nstatic void vs_head_end(void)",
                FETCH + "\n/* The token's last packet is used. */\nstatic void vs_head_end(void)")
    return edit(data, '    debugf(TAG ",MEDIA,build=" BUILD ',
                """    {
        extern unsigned char tb_top_rank[128];
        extern unsigned tb_top_tokens,tb_top_offers,tb_pk_top_halved;
        char line[400];
        unsigned used=0;
        for (unsigned i=0;i<tb_top_tokens && i<128u;++i)
            used+=(unsigned)snprintf(line+used,sizeof line-used,"%u.",(unsigned)tb_top_rank[i]);
        debugf("TBDS,TOP,tokens=%u,offers=%u,halved=%u,ranks=%s\\n",tb_top_tokens,tb_top_offers,tb_pk_top_halved,line);
    }
    debugf(TAG ",MEDIA,build=" BUILD """)


def core(data):
    begin, end = "extern bool hp_open(void);\nextern const void *hp_read(unsigned);\n", '    return fail("packed output head");\n}\n'
    if data.count(begin) != 1 or data.count(end) != 1 or data.index(begin) > data.index(end):
        raise ValueError("the output layer moved")
    return data[:data.index(begin)] + (HERE / "top_bits_head.inc").read_text() + data[data.index(end) + len(end):]


def apply(unit, data, lba):
    if unit.name == "native.c":
        return native(data, lba)
    if unit.name == "tinybrain.c":
        return core(data)
    if unit.name == "packed_kernels.c":
        return data + "\n" + words() + (KERNEL / "top_bits.c").read_text()
    return data


if __name__ == "__main__":
    write(*sys.argv[1:])

# Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c
