"""--rom-preload FILE: what stays in cartridge memory for a whole reply can already be in the ROM
file, which the SC64 menu copies to 0x10000000 and up before the program starts.

The build writes FILE, the list of card sectors and their places, taken from the program's own
tables. `python3 rom_preload.py FILE ROM OUT` then makes the 64 MB image. The output layer's rows,
the part of its first-pass table that stays in cartridge memory and the attention blocks are the
same for every prompt. Nothing in the image comes from prompts (owner, 12-31): expert n lies in
place n of its layer. The prompt still picks which experts get the long places; one that is
already in a place of the right size is not read again. A header after the last block carries a
number of this layout, the expert of each place and sums over one word in every STEP bytes, one for
the fixed blocks and one for each place. The program compares them at the start, because the header
outlives a reset and other programs: if a fixed block was overwritten nothing counts as there, and a
place filled with something else counts as empty. Then the card is read as before."""
import json
import re
import sys
import zlib

BASE, LIMIT, SLOTS = 0x10000000, 0x13fe0000, 288
HEAD = 8+5*SLOTS        # number, the fixed blocks' sum, a sum and an expert's number for each place
STEP = 8192             # the smallest block a program puts anywhere but between others is 27 KB

STATE = """
/* What the ROM file brought (rom_preload.py). */
static uint8_t rom_expert[%d];
static uint8_t rom_ready[%d];      /* and is it still there? */
static bool rom_there;
""" % (SLOTS, SLOTS)

PICK = """
/* Places of one size are alike: give each expert the one it is already in. Places that stay
 * free this time keep what the ROM brought, as far as nothing else holds it. */
static void rom_pick(unsigned slot,uint8_t *next,unsigned count)
{
    uint32_t held=0;
    for (unsigned j=0;j<count;j++) {
        const unsigned e=rom_expert[slot+j];
        if (!rom_ready[slot+j]) continue;
        for (unsigned i=0;i<count;i++)
            if (next[i]==e && mf_length[slot+i]==mf_length[slot+j] &&
                mf_down[slot+i].size==mf_down[slot+j].size) {
                next[i]=next[j];
                next[j]=(uint8_t)e;
                break;
            }
    }
    for (unsigned i=0;i<count;i++) if (next[i]<MR_EMPTY) held|=1u<<next[i];
    for (unsigned i=0;i<count;i++) {
        const unsigned e=rom_expert[slot+i];
        if (next[i]==MR_EMPTY && rom_ready[slot+i] && !(held>>e&1u)) {
            next[i]=(uint8_t)e;
            held|=1u<<e;
        }
    }
    for (unsigned i=0;i<count;i++) {
        unsigned e=0;
        if (next[i]==MR_EMPTY) {
            while (e<MR_EMPTY && held>>e&1u) ++e;
            next[i]=(uint8_t)e;
            held|=1u<<e;
        }
        mr_ready[slot+i]=rom_ready[slot+i] && next[i]==rom_expert[slot+i] ? next[i] : MR_EMPTY;
    }
}
"""


def edit(data, old, new):
    if data.count(old) != 1:
        raise ValueError(f"--rom-preload: {data.count(old)} matches of {old[:70]!r}")
    return data.replace(old, new)


def table(data, name):
    found = re.search(re.escape(name)+r"=\s*\{(.*?)\};", data, re.S)
    if not found:
        raise ValueError(f"--rom-preload: no table {name}")
    return found[1]


def numbers(text):
    return [int(x, 0) for x in re.findall(r"0x[0-9a-fA-F]+|\d+", text)]


def groups(data, name):
    return [numbers(x) for x in re.findall(r"\{([^{}]*)\}", table(data, name))]


def rows_place(data):
    return int(re.search(r"\bRH_CART=(0x[0-9a-f]+)u", data)[1], 16)


def places(data, rows):
    """Fixed pieces (sector, sectors, place) and the experts' places, from the program's tables."""
    moves = groups(data, "vf_moves[66]")

    def card(lba, sectors):
        for first, end, size, bands, to, group, band in moves:
            if first <= lba < end:
                at, rest = divmod(lba-first, size)
                if rest or sectors != size:
                    raise ValueError("--rom-preload: a block does not lie as the card table says")
                return to+at//bands*group+at % bands*band
        return lba

    blocks, home = groups(data, "jvt_attn_keys[]"), numbers(table(data, "jpk_by_index[RQ_BANDS]"))
    fixed = [list(r) for r in rows]
    fixed += [[card(lba, size//512), size//512, place]
              for (lba, place, size), code in zip(blocks, home, strict=True) if not code]
    down = {int(i): (int(a, 16), int(n)) for i, a, n in
            re.findall(r"\[(\d+)\]=\{(0x[0-9a-f]+)u,(\d+)\}", table(data, "mf_down[MRP_STORAGE]"))}
    base, length = numbers(table(data, "mr_base[MRP_STORAGE]")), numbers(table(data, "mf_length[MRP_STORAGE]"))
    if not len(base) == len(length) == SLOTS:
        raise ValueError("--rom-preload: the number of places changed")
    return {"fixed": fixed, "slots": [[base[i], length[i], *down.get(i, (0, 0))] for i in range(SLOTS)],
            "first": numbers(table(data, "vo_first[]")), "step": numbers(table(data, "vo_step[]"))}


def apply(data, out, rows):
    """native.c, after every other change. `rows`: the output layer's pieces."""
    plan = places(data, rows)
    ends = [at+n*512 for _, n, at in plan["fixed"]]
    ends += [a+n*27648 for a, n, _, _ in plan["slots"] if n]+[a+n for _, _, a, n in plan["slots"] if n]
    head = max(ends)
    if head+HEAD > LIMIT:
        raise ValueError(f"--rom-preload: the last block ends at {head:#x}, no room before {LIMIT:#x}")
    plan["head"] = head
    spans = []
    for a, b in sorted((at, at+n*512) for _, n, at in plan["fixed"]):
        if spans and spans[-1][0]+spans[-1][1] == a:
            spans[-1][1] += b-a
        else:
            spans.append([a, b-a])
    plan["spans"], plan["step_bytes"] = spans, STEP
    plan["number"] = number = zlib.crc32(json.dumps(plan).encode()) | 1
    out.write_text(json.dumps(plan))
    data = edit(data, "static void mr_session(struct v8_image_c *c, bool check)\n{\n", STATE+f"""
static uint32_t rom_sum(struct v8_image_c *c, uint32_t s, uint32_t at, uint32_t bytes)
{{
    for (uint32_t i=0;i<bytes;i+={STEP}u) s=s*0x01000193u^v8c_peek(c,at+i);
    return s;
}}

static void rom_open(struct v8_image_c *c)
{{
    static const uint32_t fixed[][2]={{{",".join(f"{{{a:#x}u,{n}u}}" for a, n in spans)}}};
    const uint32_t at={head:#x}u;
    rom_there=v8c_peek(c,at)=={number:#x}u;
    if (rom_there) {{
        uint32_t s=0;
        for (unsigned i=0;i<{len(spans)}u;i++) s=rom_sum(c,s,fixed[i][0],fixed[i][1]);
        rom_there=s==v8c_peek(c,at+4);
    }}
    for (unsigned i=0;i<{SLOTS}u;i++) {{
        rom_expert[i]=rom_there ? v8c_peek(c,at+{8+4*SLOTS}+(i&~3u))>>(24-8*(i&3u))&255u : MR_EMPTY;
        rom_ready[i]=false;
        if (!rom_there || !(mf_length[i] || mf_down[i].base)) continue;
        uint32_t s=rom_sum(c,0,mr_base[i],27648u*mf_length[i]);
        if (mf_down[i].base) s=rom_sum(c,s,mf_down[i].base,mf_down[i].size);
        rom_ready[i]=s==v8c_peek(c,at+8+4*i);
    }}
}}

static void mr_session(struct v8_image_c *c, bool check)
{{
    if (!check) rom_open(c);
""")
    data = edit(data, "    if (rh.phase==1) mr_choose(fan,mr_wave.prior,mr_wave.next_id,count);\n",
                "    if (rh.phase==1) {\n        mr_choose(fan,mr_wave.prior,mr_wave.next_id,count);\n"
                "        if (rom_there) rom_pick(slot,mr_wave.next_id,count);\n    }\n")
    data = edit(data, "#define MR_SP_JOINED ", PICK+"\n#define MR_SP_JOINED ")
    data = edit(data, "        if (!code) {\n            if (!vq_sd(card,",
                "        if (!code && rom_there) {\n            if (!vs_pi(p->source,p->bytes,0)) v8c_retain(&controller,243);\n"
                "        } else if (!code) {\n            if (!vq_sd(card,")
    end = sum(n for _, n, _ in rows)
    data = edit(data, "    rh.lo=v8c_peek(c,RH_CART-4);\n", f"    if (rom_there) rom_rows({end}u);\n    rh.lo=v8c_peek(c,RH_CART-4);\n")
    data = edit(data, "static unsigned er_next,er_early;\n", "static unsigned er_next,er_early;\nstatic void rom_rows(unsigned n) { er_next=n; }\n")
    data = "static void rom_rows(unsigned);\n"+data
    return edit(data, '    debugf("TBDS,ROWS,early=', '    {\n        unsigned n=0;\n'
                f'        for (unsigned i=0;i<{SLOTS}u;i++) n+=rom_ready[i];\n'
                '        debugf("TBDS,ROM,there=%u,experts=%u\\n",rom_there,n);\n    }\n    debugf("TBDS,ROWS,early=')


def contents(plan):
    """Every piece of the image with its card sectors, and each place's expert."""
    pieces = [tuple(x) for x in plan["fixed"]]
    chosen = []
    for i, (base, length, down, size) in enumerate(plan["slots"]):
        layer, expert = divmod(i, 24)
        chosen.append(expert)
        lba = plan["first"][layer]+expert*plan["step"][layer]
        if length:
            pieces.append((lba, length*54, base))
        if size:
            pieces.append((lba+16*54, size//512, down))
    return pieces, chosen


def header(plan, chosen, read):
    """`read(place)`: a word of the image."""
    def add(s, at, size):
        for i in range(0, size, plan["step_bytes"]):
            s = s*0x01000193 % 2**32 ^ read(at+i)
        return s

    fixed = 0
    for at, size in plan["spans"]:
        fixed = add(fixed, at, size)
    sums = [add(add(0, base, length*27648), down, size) for base, length, down, size in plan["slots"]]
    for first in range(0, SLOTS, 24):
        used = [s for s, (_, length, _, size) in zip(sums[first:first+24], plan["slots"][first:first+24]) if length or size]
        if len(set(used)) != len(used):
            raise ValueError("two experts of a layer have the same sum")
    return b"".join(x.to_bytes(4, "big") for x in (plan["number"], fixed, *sums))+bytes(chosen)


if __name__ == "__main__":
    plan = json.loads(sys.argv[1]) if sys.argv[1][:1] == "{" else json.load(open(sys.argv[1]))
    pieces, chosen = contents(plan)
    rom = open(sys.argv[2], "rb").read()
    first = min(p[2] for p in pieces)
    if BASE+len(rom) > first:
        raise SystemExit(f"the program ends at {BASE+len(rom):#x}, past the first block at {first:#x}")
    spans = sorted((at, at+n*512) for _, n, at in pieces)
    if any(a[1] > b[0] for a, b in zip(spans, spans[1:])) or spans[-1][1] > plan["head"]:
        raise SystemExit("two blocks overlap")
    image = bytearray(plan["head"]+HEAD-BASE)
    image[:len(rom)] = rom
    for lba, n, at in pieces:           # the card's sectors, from standard input in this order
        block = sys.stdin.buffer.read(n*512)
        if len(block) != n*512:
            raise SystemExit("the card's sectors ended early")
        image[at-BASE:at-BASE+n*512] = block
    image[plan["head"]-BASE:] = header(plan, chosen, lambda a: int.from_bytes(image[a-BASE:a-BASE+4], "big"))
    image += bytes(-len(image) % 512)
    open(sys.argv[3], "wb").write(image)
    print(f"{len(image)} bytes, {len(pieces)} pieces, {sum(n for _, n, _ in pieces)*512/1e6:.1f} MB kept")

# Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c
