"""Lower the fixed expert prefixes and ranked tails of the linked B2 map."""

import json
from pathlib import Path
import re
import zlib

import rom_preload as rom

BAND = 27648
PAGE_BYTES_RELEASED = BAND
LAYOUT = Path(__file__).resolve().parents[4] / "work/sd-layout/task11-linked-b2.json"


def row(values):
    return ",".join(f"{v:#x}u" for v in values)


def initializer(data, name, value):
    old = rom.table(data, name)
    return rom.edit(data, f"{name}={{{old}}}", f"{name}={{{value}}}")


def replace_function(data, signature, body):
    start = data.index(signature)
    end = data.index("\n}", start) + 2
    return data[:start] + signature + "\n{\n" + body + "\n}" + data[end:]


def extents(spans):
    merged = []
    for a, b in sorted(spans):
        if merged and a < merged[-1][1]:
            raise ValueError(f"--two-blocks: overlap at {a:#x}")
        if merged and a == merged[-1][1]:
            merged[-1][1] = b
        else:
            merged.append([a,b])
    return merged


def layout(plan):
    spec = json.loads(LAYOUT.read_text())
    prefixes, suffixes, downs = [
        [list(map(lambda s: int(s, 16), line)) for line in spec[key]]
        for key in ("prefix_by_expert", "suffix_by_rank", "kept_down_by_rank")
    ]
    pages = {int(a,16):n for a,n in spec["pages"]}
    if (len(prefixes) != len(suffixes) or len(prefixes) != len(downs) or
        len(prefixes) != rom.SLOTS or any(len(a) != 2 or a[1]-a[0] != BAND for a in prefixes)
        or any(len(a) not in (0,12,14) for a in suffixes) or
        len(pages) != 8 or sorted(pages.values()) != [2*BAND]*2+[3*BAND]+[4*BAND]*5):
        raise ValueError("--two-blocks: unexpected layout")
    sizes = [n for _,_,_,n in plan["slots"]]
    if any(len(d) != bool(n) for d,n in zip(downs,sizes,strict=True)):
        raise ValueError("--two-blocks: down slab ranks changed")
    expert = extents([(a,a+length*BAND) for a,length,_,_ in plan["slots"] if length]
                     +[(a,a+n) for _,_,a,n in plan["slots"] if n])
    linked = extents([(a,a+BAND) for blocks in prefixes+suffixes for a in blocks]
                     +[(d[0],d[0]+n) for d,n in zip(downs,sizes,strict=True) if d])
    if expert != linked:
        raise ValueError("--two-blocks: physical expert guard extents moved")
    guarded = [(a-4,b+4) for a,b in linked]
    guarded += [(a-4,a+n+4) for a,n in pages.items()]
    occupied = extents(guarded + [(a,a+512*n) for _,n,a in plan["fixed"]])
    if occupied[-1][1] > plan["head"]+4 or plan["head"]+rom.HEAD > rom.LIMIT:
        raise ValueError("--two-blocks: extent crosses cartridge limit or header")
    return prefixes, suffixes, downs, sizes, pages


def apply(data, out, rows):
    # Reuse the fixed-content validation and the existing host image format.
    data = rom.apply(data, out, rows)
    plan = json.loads(out.read_text())
    prefixes, suffixes, downs, sizes, pages = layout(plan)
    prefix = [p[0] for p in prefixes]
    flat = []
    starts = []
    for blocks in suffixes:
        starts.append(len(flat))
        flat.extend(blocks)
    data = initializer(data,"mf_length[MRP_STORAGE]",",".join(str(2+len(s)) for s in suffixes))
    # The recorded neighboring words remain at the same physical down extents.
    down_table = ",".join(f"[{i}]={{{d[0]:#x}u,{n}}}" for i,(d,n) in
                          enumerate(zip(downs,sizes,strict=True)) if d)
    data = initializer(data,"mf_down[MRP_STORAGE]",down_table)
    anchor = "static uint32_t mf_guards[MRP_STORAGE][2];"
    data = rom.edit(data,anchor,anchor+f"""
static uint8_t rom_ready[{rom.SLOTS}];
static const uint32_t tb_prefix[] = {{{row(prefix)}}};
static const uint32_t tb_suffix[] = {{{row(flat)}}};
static const uint16_t tb_suffix_at[] = {{{','.join(map(str,starts))}}};

/* Rank supplies only the suffix and down destination. The expert owns its pair. */
static uint32_t tb_expert_home(unsigned slot,unsigned expert,unsigned block)
{{
    if (block<2u) return tb_prefix[(slot/24u)*24u+expert]+block*{BAND}u;
    if (block<mf_length[slot]) return tb_suffix[tb_suffix_at[slot]+block-2u];
    return block==MRD_GATE_PACKETS ? mf_down[slot].base : 0;
}}

static bool tb_expert_hit(unsigned slot,unsigned expert,unsigned block)
{{
    return block<2u ? rom_ready[(slot/24u)*24u+expert] : mr_ready[slot]==expert;
}}
""")
    data = rom.edit(data,rom.STATE,"\nstatic bool rom_there;\n")
    data = rom.edit(data,rom.PICK,"")
    data = rom.edit(data,"        if (rom_there) rom_pick(slot,mr_wave.next_id,count);\n","")
    plan["slots"] = [[a,2,0,0] for a in prefix]
    del plan["number"]
    plan["number"] = number = zlib.crc32(json.dumps(plan).encode()) | 1
    out.write_text(json.dumps(plan))
    data = rom.edit(data, "static bool mr_slot_source(unsigned slot,const struct mrd_transfer *packet,unsigned *address)\n"
                    "{\n    return mrp_source(slot,vt_offset(packet),vt_bytes(packet->padded),address);\n}",
                    "static bool tb_slot_source(unsigned slot,unsigned expert,unsigned block,unsigned *address)\n"
                    "{\n    *address=tb_expert_home(slot,expert,block);\n    return *address!=0;\n}")
    for old,new in (
        ("mr_slot_source(*slot,&p,source)", "tb_slot_source(*slot,e,j,source)"),
    ):
        if data.count(old) != 2:
            raise ValueError("--two-blocks: retained reader shape changed")
        data = data.replace(old,new)
    data = rom.edit(data,"!mrp_source(s,vt_offset(&packet),vt_bytes(packet.padded),&expected)",
                    "!tb_slot_source(s,e,i,&expected)")
    data = rom.edit(data,"!mr_slot_source(slot,&packet,&dest)","!tb_slot_source(slot,expert,i+j,&dest)")
    data,count = re.subn(r"rom_there=v8c_peek\(c,at\)==0x[\da-f]+u;",
                         f"rom_there=v8c_peek(c,at)=={number:#x}u;",data)
    if count != 1:
        raise ValueError("--two-blocks: preload marker moved")
    before = data.index("        rom_expert[i]=")
    end = data.index("\n    }",before)
    data = data[:before]+"""        rom_ready[i]=rom_there &&
            rom_sum(c,0,tb_prefix[i],2u*27648u)==v8c_peek(c,at+8u+4u*i);
""".rstrip()+data[end:]
    # Capture image hits at open, before cold card reads populate more pairs.
    data = rom.edit(data,"static bool rom_there;","static bool rom_there;\nstatic unsigned tb_image_hits;")
    data = rom.edit(data,"    for (unsigned i=0;i<288u;i++) {\n        rom_ready",
                    "    tb_image_hits=0;\n    for (unsigned i=0;i<288u;i++) {\n        rom_ready")
    data = rom.edit(data,"==v8c_peek(c,at+8u+4u*i);","==v8c_peek(c,at+8u+4u*i);\n        tb_image_hits+=rom_ready[i];")
    data = rom.edit(data,'        unsigned n=0;\n        for (unsigned i=0;i<288u;i++) n+=rom_ready[i];\n',
                    '        unsigned n=tb_image_hits;\n')
    sig = "static uint32_t vs_home(unsigned slot,unsigned ordinal,const struct mrd_transfer *p)"
    data = replace_function(data,sig,"    (void)p;\n    return tb_expert_home(slot,expert,ordinal);")
    data = rom.edit(data,sig,"static uint32_t vs_home(unsigned slot,unsigned expert,unsigned ordinal,const struct mrd_transfer *p)")
    for old,new in (
        ("vs_home(slot,vs.band,p)","vs_home(slot,expert,vs.band,p)"),
        ("vs_home(slot,vs.band+n,p+n)","vs_home(slot,expert,vs.band+n,p+n)"),
        ("vs_home(slot,ordinal,&vs.packet)","vs_home(slot,expert,ordinal,&vs.packet)"),
        ("if (!home || mr_ready[slot]!=expert)","if (!home || !tb_expert_hit(slot,expert,vs.band))"),
        ("    mr_join(home ? 4 : 3,home && mr_ready[slot]==expert,vs.packet.padded);",
         "    mr_join(home ? 4 : 3,home && tb_expert_hit(slot,expert,ordinal),vs.packet.padded);"),
        ("        mr_wave.joined[mr_wave.slot_by_expert[e]]|=1u<<(mr_wave.next%MR_BANDS);",
         "        unsigned ordinal=mr_wave.next%MR_BANDS;\n"
         "        if (ordinal==1u) rom_ready[mr_wave.layer*24u+e]=true;\n"
         "        mr_wave.joined[mr_wave.slot_by_expert[e]]|=1u<<ordinal;"),
        ("if (!mr_slot_source(slot,p,source)) return false;",
         "*source=tb_expert_home(slot,jv.expert,a->request);"),
        ("    *hit=*source && mr_ready[slot]==jv.expert;",
         "    *hit=*source && tb_expert_hit(slot,jv.expert,a->request);"),
        ("if (!mr_slot_source(slot,&packet,source) || (mr_wave.joined[id]&(1u<<j))) return -1;",
         "if (mr_wave.joined[id]&(1u<<j)) return -1;\n"
         "        unsigned home=tb_expert_home(slot,e,j);\n"
         "        if (!home) { mr_wave.started=true; return 3; }\n"
         "        *source=home;"),
        ("*hit=mr_wave.prior[id]==e && mr_ready[slot]==e;\n"
         "        if (mr_wave.prior[id]==e && !*hit) return -1;\n"
         "        if (!*hit) mr_ready[slot]=MR_EMPTY;",
         "*hit=tb_expert_hit(slot,e,j);"),
    ):
        data = rom.edit(data,old,new)
    # Keep the baseline physical order. Source-index permutations move size with source.
    short = next(a for a,n in pages.items() if n==3*BAND)
    data = rom.edit(data,"if (mf_length[slot] || mf_down[slot].base || mr_size[slot]!=VS_WIDE)",
                    "if (mr_size[slot]!=VS_WIDE)")
    data = rom.edit(data,"vs.size[2+i]=VS_WIDE;",f"vs.size[2+i]=mr_base[slot]=={short:#x}u ? {3*BAND}u : VS_WIDE;")
    addresses = [p for a,n in pages.items() for p in (a-4,a+n)]
    data,count = re.subn(r"static const uint32_t vs_guards\[4\]=\{[^}]+\};",
                         f"static const uint32_t vs_guards[] = {{{row(addresses)}}};",data)
    if count != 1:
        raise ValueError("--two-blocks: wave guards moved")
    data = rom.edit(data,"size[VS_PAGES],guard[4]","size[VS_PAGES],guard[2*VS_PAGES]")
    data = rom.edit(data,"i<4;i++) vs.guard[i]=", "i<JV_LEN(vs_guards);i++) vs.guard[i]=")
    data = rom.edit(data,"i<4;i++)\n        if (v8c_peek(c,vs_guards[i])",
                    "i<JV_LEN(vs_guards);i++)\n        if (v8c_peek(c,vs_guards[i])")
    return data


def linked_experts(values, add_home):
    """Export the addresses kept in the linked reader's tables."""
    prefix = [a for a, in values("tb_prefix","I")]
    suffix = [a for a, in values("tb_suffix","I")]
    starts = [a for a, in values("tb_suffix_at","H")]+[len(suffix)]
    for expert,a in enumerate(prefix):
        add_home(f"expert_prefix.{expert}","cart",a,2*BAND,
                 acquire="image_or_first_read",release="quiesced_handback")
    for rank,(first,last) in enumerate(zip(starts,starts[1:])):
        spans = extents((a,a+BAND) for a in suffix[first:last])
        for i,(a,b) in enumerate(spans):
            add_home(f"expert_suffix.{rank}.{i}","cart",a,b-a,
                     acquire="layer_prefill_rank",release="quiesced_handback")


# Author · Codex (GPT-6) · 01a2cdaa-f0c1-76a0-9683-e0b4548add77
