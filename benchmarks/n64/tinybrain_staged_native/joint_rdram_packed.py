"""Bind exact packed attention bands to guarded RDRAM for a matched PI replay."""
from dataclasses import dataclass
import re

from joint_precision_v8 import symbols
from resident_frequency_build import edit

SCHEMA = "b50-full-memory-v1"


@dataclass(frozen=True)
class Band:
    key: str
    lba: int
    cart: int
    offset: int
    padded: int


@dataclass(frozen=True)
class Binding:
    capacity: int
    bands: tuple[Band, ...]
    grant: tuple[int, int]
    heap_bytes: int

    def verify(self, nm):
        linked = symbols(nm)
        lo, hi = linked["jpk_store"]
        bss = re.search(r"^([0-9a-f]+) B __bss_end$", nm, re.M)
        if (lo % 64 or hi - lo != self.capacity or not bss or
                not 0x80000400 <= lo < hi == int(bss[1], 16) <= 0x807f0000):
            raise ValueError("packed retention storage outside linked BSS")
        if self.grant and ((lo,hi)!=self.grant or int(bss[1],16)+self.heap_bytes>0x807f0000):
            raise ValueError("rebind packed retention against the final runtime and heap")
        for name, (start, end) in linked.items():
            if name != "jpk_store" and start < hi and lo < end:
                raise ValueError("packed retention storage overlaps " + name)
        return {band.key: [lo + band.offset - 4, lo + band.offset + band.padded + 4]
                for band in self.bands}

    def verify_schedule(self, waves):
        by_lba = {b.lba:(i,b) for i,b in enumerate(self.bands)}
        covered = set()
        indices = []
        for wave in waves["waves"]:
            if wave["role"] not in ("q","k","v","o"):
                continue
            for request, packet in enumerate(wave["packets"]):
                entry = by_lba.get(packet["lba"])
                indices.append(0 if entry is None else entry[0]+1)
                if entry is None:
                    continue
                _, band = entry
                actions = wave["actions"]
                visited = [i for i, action in enumerate(actions) if action[0]==request]
                expected = ["PI_ISSUE","PI_JOIN_RESTORE","USE","RELEASE"]
                # The visit is in place, so the only action allowed inside it is
                # the issue of the next band, once this one is joined.
                early = (len(visited)==len(expected) and visited[2]==visited[1]+2 and
                         actions[visited[1]+1][:2]==[request+1,"PI_ISSUE"] and
                         wave["packets"][request+1]["lba"] not in by_lba)
                steps = [0,1,2+early,3+early]
                if (len(visited)!=len(expected) or visited!=[visited[0]+i for i in steps] or
                        [actions[i][1] for i in visited]!=expected or
                        len({tuple(actions[i][2:]) for i in visited})!=1 or
                        (packet["source"],packet["bytes"])!=(band.cart,band.padded) or
                        band.lba in covered):
                    raise ValueError("packed retention requires one serial visit for "+band.key)
                covered.add(band.lba)
        if covered != by_lba.keys() or len(indices)!=384:
            raise ValueError("missing retained bands in token schedule")
        return tuple(indices)

    def verify_cold(self, cold, split):
        selected = {band.lba:band for band in self.bands}
        covered = set()
        chunks = {}
        for chunk in split["chunks"]:
            chunks.setdefault(chunk["id"],[]).append(chunk)
        for group in cold["groups"]:
            if group["role"] not in ("q","k","v","o"):
                continue
            for i,request in enumerate(group["requests"]):
                band = selected.get(request["lba"])
                if band is None:
                    continue
                owners = [chunk for chunk in chunks.get(group["id"],())
                          if chunk["first"] <= i < chunk["first"]+chunk["count"]]
                if (len(owners)!=1 or owners[0]["backend"]!="compound" or owners[0]["actions"] or
                        (request["cart"],request["sectors"]*512)!=(band.cart,band.padded) or
                        band.lba in covered):
                    raise ValueError("relocated cold band has a split SD owner "+band.key)
                covered.add(band.lba)
        if covered!=selected.keys():
            raise ValueError("missing retained band in cold schedule")

    def apply(self, unit, data, indices):
        if unit.name == "tinybrain.c":
            anchor = "static const void *fetch_projection("
            data = edit(data, anchor, "extern const void *jpk_cold_payload(unsigned,unsigned,const void *);\n" + anchor)
            return edit(data, "b.padded_bytes>65536 ||\n        v8_read_band(packed_reader,packed_base,packed_size,&b,buffer,sizeof buffer,&p)) return NULL;\n    return p;",
                        "b.padded_bytes>65536 ||\n        v8_read_band(packed_reader,packed_base,packed_size,&b,buffer,sizeof buffer,&p)) return NULL;\n    return jpk_cold_payload(b.sector,b.padded_bytes,p);")
        if unit.name != "native.c":
            return data
        rows = "\n".join(f"    {{{b.lba}u,{b.cart}u,{b.offset}u,{b.padded}u}}, /* {b.key} */"
                         for b in self.bands)
        return controller(data, rows, indices, self.capacity)


def early_groups(groups, waves):
    """Give the placement's dense groups the same action order and landings."""
    dense = iter(waves["waves"])
    result = []
    for group in groups:
        if group["kind"]=="dense":
            actions = next(dense)["actions"]
            slot = {i:ram for i,op,_,ram in actions if op=="PI_ISSUE"}
            group = dict(group,actions=actions,requests=[
                dict(q,ram=waves["layout"][slot[i]][0]) for i,q in enumerate(group["requests"])])
        result.append(group)
    return result


def early_waves(waves, retained):
    """Issue each transferred attention band while the band before it is folded.

    Retained bands are used in place, so their own issue stays next to the join.
    """
    result = dict(waves, waves=[])
    for wave in waves["waves"]:
        if wave["role"] not in ("q","k","v","o"):
            result["waves"].append(wave)
            continue
        actions = []
        packets = wave["packets"]
        issued = False
        for i in range(len(packets)):
            if not issued:
                actions.append([i,"PI_ISSUE",0,i%2])
            actions.append([i,"PI_JOIN_RESTORE",0,i%2])
            issued = i+1<len(packets) and packets[i+1]["lba"] not in retained
            if issued:
                actions.append([i+1,"PI_ISSUE",0,(i+1)%2])
            actions += [[i,"USE",0,i%2],[i,"RELEASE",0,i%2]]
        result["waves"].append(dict(wave,actions=actions))
    return result


def bind_floorplan(plan, placement, *, scout):
    if plan.get("schema") != SCHEMA:
        raise ValueError("expected the selected full-memory b50 floorplan")
    case = plan["cases"][plan["selected_case_id"]]
    layout = case["rdram"]
    base, end = layout["section"]
    if base % 64 or end<=base or not layout["allocations"]:
        raise ValueError("invalid planned storage section")
    first = 16136448
    catalog = {}
    for group in placement["groups"]:
        if group["role"] in ("q","k","v","o"):
            for i, r in enumerate(group["requests"]):
                catalog[f"{group['id']}.{i}"] = (group, r)
    keys, lbas, spans, result = set(), set(), [], []
    for row in layout["allocations"]:
        key = row["id"]
        group, request = catalog[key]
        band = row["band"]
        padded, start = row["size"], row["address"]
        lba, cart = request["lba"], request["cart"]
        if (key in keys or lba in lbas or group["mode"] != "resident" or
                (band["id"],band["image"],band["layer"],band["expert"],band["role"]) !=
                (key,case["image"],group["layer"],None,group["role"]) or
                (band["row"],band["file_offset"],band["lba"],band["sd_sectors"],
                 band["valid_bytes"],band["pi_bytes"],band["pi_offset"]) !=
                (request["row"],(lba-first)*512,lba,request["sectors"],
                 request["valid_bytes"],request["pi_bytes"],0) or
                row["original_cart_range"] != [cart,cart+padded] or row["pi_valid_offset"] or
                row["cold_cart_address"]!=0x12000200 or row["warm_cart_backing"] is not False or
                row["acquire"]!="prefill.join_restore" or row["release"]!="quiesced_handback" or
                request["skip"] or padded != request["sectors"]*512 or request["pi_bytes"] != padded):
            raise ValueError("packed placement differs from resident request " + key)
        lo, hi = start-4, start+padded+4
        if (start % 64 or not base <= lo < hi <= end or
                row["guarded_range"] != [lo, hi] or any(a < hi and lo < b for a,b in spans)):
            raise ValueError("invalid packed range or guards " + key)
        spans.append((lo,hi))
        keys.add(key)
        lbas.add(lba)
        result.append(Band(key,lba,cart,start-base,padded))
    if sum(b.padded for b in result) != layout["payload_bytes"]:
        raise ValueError("packed retention totals differ from selected case")
    # Reserve only the covered portion. Slack in the proposed range is available
    # for other linked objects and must appear explicitly in the final ledger.
    extent = (max(hi for _,hi in spans)-base+15)&~15
    heap_lo,heap_hi = layout["reservations"]["rebased_heap"]
    return Binding(extent,tuple(result),() if scout else (base,base+extent),heap_hi-heap_lo)


def controller(data, rows, indices, capacity):
    roll_proto = "static bool jpk_stage(unsigned,unsigned,unsigned,const void *);"
    anchor = "static inline void v8c_roll_fill("
    data = edit(data, anchor, roll_proto+"\n"+anchor)
    data = edit(data, "(source==V8C_CART)!=(lba<V8C_PACKED_FIRST))",
                "(source==V8C_CART)!=(lba<V8C_PACKED_FIRST || jpk_stage(lba,sectors,source,ram)))")
    data = edit(data, "(scratch ? hit || lba>=V8C_PACKED_FIRST :",
                "(scratch ? hit || (lba>=V8C_PACKED_FIRST && !jpk_stage(lba,sectors,source,ram)) :")
    declarations = """static void *jpk_cold(int,bool,unsigned,unsigned,unsigned,void *);
static void jpk_cold_release(void);
static bool jpk_landing(const void *,unsigned);
static void jpk_handback(void);
static inline void jd_sample(void);
"""
    anchor = "static void jc_cold(int,bool,unsigned,unsigned,unsigned,void *);"
    data = edit(data, anchor, declarations + anchor)
    data = edit(data, "    if (js_cold(c,head,hit,lba,source,bytes,ram)) return 0;",
                """    ram=jpk_cold(head,hit,lba,source,bytes,ram);
    bool retained=jpk_landing(ram,bytes);
    if (js_cold(c,head,hit,lba,source,bytes,ram)) return 0;""")
    data = edit(data, "    jc_cold(head,hit,lba,source,bytes,ram);",
                "    jc_cold(head,hit,lba,source,bytes,ram);\n    if (retained) source=V8C_CART;")
    data = edit(data, "    v8c_roll_fill(&controller,lba,bytes/512u,source,ram);",
                "    v8c_roll_fill(&controller,lba,bytes/512u,jpk_landing(ram,bytes) ? V8C_CART : source,ram);")
    data = edit(data, "    jv_finish();\n    v8c_hp_finish(c);",
                "    jv_finish();\n    v8c_hp_finish(c);\n    jpk_handback();")
    data = edit(data, "    if (i>=stream->count || (uintptr_t)ram!=(uintptr_t)tbmd_packet())",
                "    if (i>=stream->count || (ram!=tbmd_packet() && !jpk_landing(ram,bytes)))")
    data = edit(data, "    jc.consumed=true;\n    jc_run(JG_DONE,0);",
                "    jc.consumed=true;\n    jc_run(JG_DONE,0);\n    jpk_cold_release();")
    data = edit(data, "|| dst!=hp_second)) || !allowed(n))",
                "|| dst!=hp_second) && !jpk_landing(dst,n)) || !allowed(n))")
    data = edit(data, "    if (slot==2) {\n        /* Native bytes",
                """    if (owner==3 && slot==2 && jpk_landing(ram,bytes)) {
        data_cache_hit_writeback_invalidate(ram,bytes);
        return slot;
    }
    if (slot==2) {
        /* Native bytes""")
    anchor = "static int jv_step(void *ctx,const struct jg_action *a)"
    index_rows = "\n".join("    "+",".join(map(str,indices[i:i+16]))+","
                           for i in range(0,len(indices),16))
    storage = (STORAGE.replace("@ROWS@",rows).replace("@SIZE@",str(capacity))
               .replace("@INDICES@",index_rows))
    data = edit(data, anchor, storage + "\n" + anchor)
    anchor = "    int rc=0;\n    switch (a->opcode) {\n    case JG_SD_ISSUE:\n        if (!MR_SP_JOINED || v8c_hp_pending() || head"
    data = edit(data, anchor, """    int rc=0;
    if (attention && (a->opcode==JG_PI_ISSUE || a->opcode==JG_PI_JOIN_RESTORE)) {
        const struct jpk_band *band=jpk_find(lba,source,sectors*512u);
        if (band) {
            if (a->request!=jv.wanted || !MR_SP_JOINED)
                return JG_BAD;
            ram=jpk_addr(band);
            if (a->opcode==JG_PI_ISSUE) {
                if (jpk_active || !jpk_ready[band-jpk_bands] || !jpk_guard(band,false))
                    return JG_BAD;
                jpk_active=band;
                jpk_kind=JPK_HIT;
                return JG_DONE;
            }
            if (jpk_active!=band || v8c_hp_pending() || v8c_tuple()!=V8C_BOOT)
                return JG_BAD;
            jv.payload=ram;
            jv.slot=a->ram;
            ++rq.visited;
            ++rq.hits;
            rq.hit_bytes+=band->bytes;
            return JG_DONE;
        }
    }
    switch (a->opcode) {
    case JG_SD_ISSUE:
        if (!MR_SP_JOINED || v8c_hp_pending() || head""")
    data = edit(data, "        ++counts->release;\n        break;\n    default:\n        return JG_BAD;\n    }\n    return rc ? JG_FAULT : JG_DONE;",
                """        if (attention && jpk_active) {
            /* The next band's PI may be running into the other landing. */
            if (jv.payload!=jpk_addr(jpk_active)) return JG_BAD;
            jpk_release();
        }
        ++counts->release;
        break;
    default:
        return JG_BAD;
    }
    return rc ? JG_FAULT : JG_DONE;""")
    data = edit(data, "ready_count!=current.reads+extra[end][0]+extra[end][3]+extra[end][4]+extra[end][6]",
                "ready_count+jpk_hits!=current.reads+extra[end][0]+extra[end][3]+extra[end][4]+extra[end][6]")
    return edit(data, "        jd_report(end);", "        jpk_report(end);\n        jd_report(end);")


STORAGE = r"""
/* This arena is linked separately from the two stream landings and native
 * dense storage. PI writes only the aligned payloads, never the guard words. */
/* The pinned SDK places COMMON after ordinary BSS. This keeps size changes
 * from moving the existing runtime owners before the retained arena. */
extern uint8_t jpk_store[@SIZE@];
__asm__(".comm jpk_store,@SIZE@,64");
static const uint16_t jpk_by_index[RQ_BANDS]={
@INDICES@
};
static const struct jpk_band {
    unsigned lba,cart,offset,bytes;
} jpk_bands[]={
@ROWS@
};
enum {
    JPK_FILL, JPK_RELOAD, JPK_HIT, JPK_TYPES,
    JPK_BANDS=sizeof jpk_bands/sizeof *jpk_bands,
    JPK_WORDS=(JPK_BANDS+31)/32,
};
static bool jpk_ready[JPK_BANDS];
static const struct jpk_band *jpk_active;
static unsigned jpk_kind,jpk_hits;
static struct jpk_counts {
    unsigned calls[JPK_TYPES], bytes[JPK_TYPES], mask[JPK_TYPES][JPK_WORDS];
} jpk_counts[JP_BOUNDARIES];

static void *jpk_addr(const struct jpk_band *band)
{
    return jpk_store+band->offset;
}

static bool jpk_guard(const struct jpk_band *band,bool init)
{
    uintptr_t p=(uintptr_t)jpk_addr(band)|0x20000000u;
    volatile uint32_t *lo=(volatile uint32_t *)(p-4u);
    volatile uint32_t *hi=(volatile uint32_t *)(p+band->bytes);
    uint32_t value=0xb50c0000u+(unsigned)(band-jpk_bands);
    if (init) {
        *lo=value;
        *hi=~value;
        MEMORY_BARRIER();
    }
    return *lo==value && *hi==~value;
}

static const struct jpk_band *jpk_find(unsigned lba,unsigned cart,unsigned bytes)
{
    unsigned request=rq_index();
    if (request>=RQ_BANDS) v8c_retain(&controller,232);
    unsigned code=jpk_by_index[request];
    if (!code) return NULL;
    const struct jpk_band *band=jpk_bands+code-1u;
    if (band->lba!=lba || band->cart!=cart || band->bytes!=bytes)
        v8c_retain(&controller,232);
    return band;
}

static bool jpk_landing(const void *p,unsigned bytes)
{
    return owner==3 && jpk_active && p==jpk_addr(jpk_active) && bytes==jpk_active->bytes;
}

/* The genuine packed source is staged only in the drained singleton
 * scratch aperture. The original cart address is a manifest identity. */
static bool jpk_stage(unsigned lba,unsigned sectors,unsigned cart,const void *ram)
{
    return cart==V8C_CART && jpk_active && jpk_kind!=JPK_HIT &&
           lba==jpk_active->lba && jpk_landing(ram,sectors*512u);
}

static void *jpk_cold(int kind,bool hit,unsigned lba,unsigned cart,unsigned bytes,void *ram)
{
    if (kind!=2) return ram;
    const struct jpk_band *band=jpk_find(lba,cart,bytes);
    if (!band) return ram;
    /* The nominal cart address may already belong to an expert front. */
    if (hit || phase_index!=1 || jpk_active || ram!=tbmd_packet() || owner!=3 || !MR_SP_JOINED)
        v8c_retain(&controller,232);
    jpk_kind=jpk_ready[band-jpk_bands] ? JPK_RELOAD : JPK_FILL;
    if (!jpk_guard(band,jpk_kind==JPK_FILL)) v8c_retain(&controller,232);
    jpk_active=band;
    return jpk_addr(band);
}

const void *jpk_cold_payload(unsigned sector,unsigned padded,const void *fallback)
{
    if (!jpk_active) return fallback;
    if (!jc.packet || !jc.restored || jc.owner!=2 || owner!=3 || fallback!=tbmd_packet() ||
        sector!=jpk_active->lba-V8C_PACKED_FIRST || padded!=jpk_active->bytes ||
        v8c_tuple()!=V8C_BOOT || !MR_SP_JOINED)
        v8c_retain(&controller,232);
    return jpk_addr(jpk_active);
}

static void jpk_release(void)
{
    const struct jpk_band *band=jpk_active;
    if (!band || phase_index>=JP_BOUNDARIES || !MR_SP_JOINED || !jpk_guard(band,false))
        v8c_retain(&controller,232);
    jd_sample();
    unsigned i=band-jpk_bands;
    struct jpk_counts *counts=jpk_counts+phase_index;
    ++counts->calls[jpk_kind];
    counts->bytes[jpk_kind]+=band->bytes;
    counts->mask[jpk_kind][i/32]|=1u<<(i%32);
    jpk_ready[i]=true;
    if (jpk_kind==JPK_HIT) ++jpk_hits;
    jpk_active=NULL;
}

static void jpk_cold_release(void)
{
    if (jc.owner==2 && jpk_active) jpk_release();
}

static void jpk_handback(void)
{
    if (jpk_active) v8c_retain(&controller,232);
    for (unsigned i=0;i<JPK_BANDS;++i)
        if (jpk_ready[i] && !jpk_guard(jpk_bands+i,false)) v8c_retain(&controller,232);
}

static void jpk_report(unsigned end)
{
    static const char *names[JPK_TYPES]={"fill_mask","reload_mask","hit_mask"};
    for (unsigned i=1;i<end;++i) {
        const struct jpk_counts *p=jpk_counts+i;
        debugf(TAG ",PACKED,i=%u,fills=%u,reloads=%u,hits=%u,fill_bytes=%u,reload_bytes=%u,hit_bytes=%u",
               i,p->calls[0],p->calls[1],p->calls[2],p->bytes[0],p->bytes[1],p->bytes[2]);
        for (unsigned k=0;k<JPK_TYPES;++k) {
            debugf(",%s=",names[k]);
            for (unsigned word=JPK_WORDS;word>0;--word) debugf("%08x",p->mask[k][word-1]);
        }
        debugf("\n");
    }
}
"""
