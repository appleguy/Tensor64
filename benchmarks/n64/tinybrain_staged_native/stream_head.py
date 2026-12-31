"""Read part of the output layer's first-pass table from cartridge memory while the RSP scans it.

joint_wave_build.py --stream N:ADDRESS applies this after start_ahead.py. The bus has little to
do during the scan, so the first N packets of the table need not stay in RDRAM: the first token
copies them from the card to ADDRESS (the layout keeps N * PV_PACKET bytes free there), and every
scan reads them again into three places of the output layer's scratch memory. All N reads enter
the queue before the scan, in front of the next token's first attention bands, so interrupts
alone keep the bus going. The scan takes the packets in a fixed order, about as fast as the bus
brings them, so the list of best rows does not depend on timing. The RDRAM goes to attention
bands, which every token would otherwise read.
"""
import preview_head
from mixed_direct_build import edit

PACKET = 16 * preview_head.BLOCK
PLACES, FIRST, STEP = 3, 2, 36          # packet k is number FIRST + k * STEP / 16 of the scan


def parse(text):
    """COUNT:ADDRESS or COUNT:ADDRESS:STEP."""
    count, at, step = (text.split(":") + [str(STEP)])[:3]
    count, at, step = int(count), int(at, 0), int(step)
    if not PLACES < count <= 48 or step < 16 or count * PACKET % 512 or FIRST + (count - 1) * step // 16 >= preview_head.ROWS // 256:
        raise ValueError("--stream: the packets must fill sectors, the queue and the scan's order")
    if at % 64 or not 0x10000000 <= at <= 0x14000000 - count * PACKET:
        raise ValueError("--stream: address")
    return count, at, step


def fetch(stream, lba):
    """The first token's copy, for preview_head.native()."""
    count, at, _ = stream
    return f"""    for (uint32_t at=0;at<{count * PACKET}u;) {{
        uint32_t n={count * PACKET}u-at;
        if (n>VS_PAGE) n=VS_PAGE;
        if (vq_sd({lba + preview_head.ROW_SECTORS}u+at/512u,n/512u,{at:#x}u+at,0)) at+=n;
        vq_poll();
    }}
"""


def native(data, stream):
    count, at, _ = stream
    data = edit(data, "/* The queue may stop and start again with packets that are read but not used. */\n", f"""
/* The packets of the output table that lie in cartridge memory (stream_head.py). */
static struct {{ uint32_t first; bool open; }} vt_stream;
static void vt_append(uint8_t *place)
{{
    vs.ring+=VS_RING-vs.ring%VS_RING+VS_BLOCK;
    vs.tail=vt_stream.first=vq.pi_put;
    vt_stream.open=true;
    for (uint32_t k=0;k<{count}u;++k) {{
        vs.from[VQ_AT(vq.pi_put)]=vs.ring;
        if (!vq_pi(place+k%{PLACES}u*{PACKET}u,{at:#x}u+k*{PACKET}u,{PACKET}u,0,
                   vt_stream.first+(k<{PLACES}u ? 0u : k-{PLACES - 1}u))) v8c_retain(&controller,232);
    }}
    vq_poll();
}}
void vt_wait(unsigned k) {{ vq_wait(vt_stream.first+k); }}
void vt_done(void) {{ vq_release(); }}

/* The queue may stop and start again with packets that are read but not used. */
""")
    data = edit(data, """void vs_ahead(void)
{
    if (rh.phase<2) return;
    vs_start();
""", """void vs_ahead(uint8_t *place)
{
    vs_start();
    vt_append(place);
    if (rh.phase<2) {
        vs.tail=vq.pi_put;
        return;
    }
""")
    data = edit(data, """    vs.batch=vs.count=0;
    vs.ring+=VS_RING-vs.ring%VS_RING+VS_BLOCK;
""", "    vs.batch=vs.count=0;\n")
    return edit(data, "    if (vs_is_ahead) vs_stop();\n",
                "    if (vt_stream.open) vs_stop();\n    vt_stream.open=false;\n")


def core(data, stream):
    data = edit(data, "PV_TURN=PV_PACKETS*PV_PACKET,", f"PV_STREAM={stream[0]}, PV_TURN=(PV_PACKETS-PV_STREAM)*PV_PACKET,")
    data = edit(data, "    _Alignas(64) uint8_t row[2][PV_CHUNK][PV_ROW];\n",
                f"    union {{ _Alignas(64) uint8_t row[2][PV_CHUNK][PV_ROW]; uint8_t place[{PLACES}][PV_PACKET]; }};\n")
    data = edit(data, "extern void vs_ahead(void);\n", "extern void vs_ahead(uint8_t *);\n")
    data = edit(data, "    vs_ahead();\n", "    vs_ahead(pv->place[0]);\n")
    data = edit(data, "/* Scores of all rows; the PV_KEEP best keys", "extern void vt_wait(unsigned),vt_done(void);\n"
                "/* Scores of all rows; the PV_KEEP best keys")
    begin, end = "    for (unsigned i=0;i<=PV_PACKETS;++i) {\n        if (i<PV_PACKETS && !tb_pv_scan(", "    pv_trim(b);\n    tb_top_offers"
    if data.count(begin) != 1 or data.count(end) != 1:
        raise ValueError("the scan moved")
    return data[:data.index(begin)] + f"""    for (unsigned i=0,k=0,before=0;i<=PV_PACKETS;++i) {{
        const bool stream=k<PV_STREAM && i>={FIRST}u+k*{stream[2]}u/16u;
        const unsigned packet=stream ? k : PV_STREAM+i-k;
        if (i<PV_PACKETS) {{
            if (stream) vt_wait(k);
            if (!tb_pv_scan(&packed_sp,stream ? pv->place[k%{PLACES}u] : pv_store+(i-k)*PV_PACKET,pv->score[i&1],limit)) return false;
        }}
        if (i) {{
            const int16_t *score=pv->score[(i-1)&1];
            limit=pv_offer(b,score,(const uint16_t *)score+256,before*256);
        }}
        if (i<PV_PACKETS && !tb_pv_wait(&packed_sp,pv->score[i&1],544)) return false;
        if (stream) {{
            vt_done();
            ++k;
        }}
        before=packet;
    }}
""" + data[data.index(end):]


def apply(unit, data, stream):
    if unit.name == "native.c":
        return native(data, stream)
    return core(data, stream) if unit.name == "tinybrain.c" else data

# Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c
