"""Optional native V6 tensor views, live from first complete read to quiesced unbind."""
from dataclasses import dataclass
import json
from pathlib import Path
import re

from joint_precision_v8 import symbols
from joint_warm_router import NATIVE_LBA, TRANSPORT, trace_input
from joint_whole_schedule import native_source, uint
from resident_frequency_build import edit

ROLES = ("router", "attention_norm", "ffn_norm", "output_norm")
REFERENCE = Path(__file__).parent / "development/v6/whole_compact.json"


@dataclass(frozen=True)
class Extent:
    name: str
    offset: int
    useful: int
    start: int
    padded: int
    jobs: tuple


def spec_from_ledger(ledger, mode="keep"):
    cart = ledger["exclusive_rank_map"]
    if cart["native"] or cart["schema"] != "tinybrain-front-rank-slots-v1":
        raise ValueError("native objects require exclusive RDRAM placement")
    plan = ledger["rdram"]["native_keep"]
    return dict(mode=mode, roles=sorted({r["role"] for r in plan["objects"]}), native_keep=plan)


def _extents(description, whole, roles, plan):
    ref = json.loads(REFERENCE.read_text())
    if (description["image"] != ref["image"] or whole["image"] != ref["image"] or
            description["sector_bytes"] != 512 or whole["native_capacity"] != 65536 or
            description["layers"] != 12 or description["experts"] != 24):
        raise ValueError("unexpected dense model or native capacity")
    expected = [g for g in ref["groups"] if g["role"] in roles]
    groups = [g for g in whole["groups"] if g["role"] in roles]
    by_name = {g["id"]: g for g in groups}
    if len(groups) != len(expected) or set(by_name) != {g["id"] for g in expected}:
        raise ValueError("missing or duplicate native group")
    native_source(groups, whole["native_capacity"], 0x12000200)
    objects = {r["id"]: r for r in plan["objects"]}
    capacity = uint(plan["total_bytes"])
    if (set(objects) != set(by_name) or len(objects) != len(plan["objects"]) or
            plan["alignment_bytes"] != 16 or capacity % 16 or capacity > 0x7f0000):
        raise ValueError("dense plan coverage, capacity or alignment")
    spans = []
    for fixed in sorted(expected, key=lambda g: (g["role"], g["layer"])):
        g = by_name[fixed["id"]]
        row = objects[g["id"]]
        start = uint(row["offset"])
        if (start < 16 or start % 16 or row["role"] != g["role"] or row["layer"] != g["layer"]):
            raise ValueError("dense object placement")
        if g.get("bootstrap") or any(g[k] != fixed[k] for k in
                ("kind", "role", "layer", "file_offset", "call_bytes", "relocation")):
            raise ValueError("changed native tensor identity")
        padded = 0
        jobs = []
        for visit, request, part in zip(g["requests"], fixed["requests"], row["requests"], strict=True):
            if (any(visit.get(k, request[k]) != request[k] for k in ("id", "role")) or
                    any(visit[k] != request[k] for k in
                        ("offset", "valid_bytes", "lba", "sectors", "skip", "pi_bytes"))):
                raise ValueError("changed native fragment")
            if (any(part[k] != request[k] for k in ("id", "lba", "sectors", "skip", "valid_bytes"))
                    or part["cart_offset"] != padded or part["rdram_offset"] != start+padded or
                    part["padded_bytes"] != request["pi_bytes"]):
                raise ValueError("dense plan fragment")
            jobs.append(request["id"])
            padded += uint(request["pi_bytes"])
        lo, hi = start-4, start+padded+4
        if (hi > capacity or row["payload_bytes"] != padded or
                row["guard_lo"] != lo or row["guard_hi"] != hi-4 or
                any(a < hi and lo < b for a,b in spans)):
            raise ValueError("dense guard or payload overlap")
        spans.append((lo,hi))
        yield Extent(g["id"], g["file_offset"], g["call_bytes"], start, padded, tuple(jobs))


def landing(nm):
    linked = symbols(nm)
    base, end = linked.get("jd_store", (0, 0))
    bss_end = re.search(r"^([0-9a-f]+) B __bss_end$", nm, re.M)
    if not bss_end or base % 64 or not 0x80000400 <= base < end <= int(bss_end[1], 16) <= 0x807f0000:
        raise ValueError("dense storage outside linked BSS or heap limit")
    for name, (lo, hi) in linked.items():
        if name != "jd_store" and lo < end and base < hi:
            raise ValueError("dense storage overlaps " + name)
    return [base, end]


def offer(kernel, requested, link, sizing):
    if "warm_router" in kernel:
        raise ValueError("select either direct router view or dense retention")
    result = dict(kernel)
    spec = kernel["rdram_dense"]
    if not sizing:
        nm = link.read_text()
        grant = landing(nm)
        if "grant" in spec and spec["grant"] != grant:
            raise ValueError("stale dense grant")
        result["rdram_dense"] = dict(spec, grant=grant)
        projection = list(symbols(nm).get("projection_input", ()))
        if projection and requested.get("router_grant") == projection:
            result["router_grant"] = projection
    return result


def bind(spec, *, description, whole, sizing, nm=None):
    keys = {"roles", "mode", "native_keep"}
    if not sizing:
        keys.add("grant")
    if not isinstance(spec, dict) or set(spec) != keys or spec["mode"] not in ("view","keep"):
        raise ValueError("dense grant required only on final link")
    roles = spec["roles"]
    if (not isinstance(roles, list) or not roles or any(r not in ROLES for r in roles)
            or len(set(roles)) != len(roles)):
        raise ValueError("invalid dense role selection")
    plan = spec["native_keep"]
    arm = Dense(tuple(_extents(description, whole, roles, plan)), tuple(spec.get("grant", ())),
                plan["total_bytes"], spec["mode"] == "keep")
    if not sizing:
        if not nm or not arm.grant or any(type(n) is not int for n in arm.grant):
            raise ValueError("dense grant or sized link missing")
        arm.verify(nm)
    return arm


@dataclass(frozen=True)
class Dense:
    extents: tuple
    grant: tuple

    size: int
    keep: bool

    def ranges(self, nm):
        self.verify(nm)
        base = landing(nm)[0]
        return {e.name: (base+e.start, base+e.start+e.padded) for e in self.extents}

    def verify(self, nm):
        lo, hi = landing(nm)
        if hi-lo != self.size or (self.grant and self.grant != (lo, hi)):
            raise ValueError("dense grant differs from linked storage")

    def apply(self, unit, data):
        if unit.name == "tinybrain.c":
            return _core(data)
        if unit.name == "v8_staged_file.c":
            rows = "\n".join(f"    {{{e.offset}u,{e.useful}u,{e.start}u,{e.padded}u}}, /* {e.name} */"
                             for e in self.extents)
            return _file(data, rows, self.size, self.keep)
        if unit.name == "native.c":
            return _controller(data)
        return data


def _core(data):
    # Keep both the scalar fallback and the prefill pack/certificate/rescore
    # on the very same LE bytes. Never select by sector alone.
    anchor = "static int norm(uint32_t offset, int count) {"
    data = edit(data, anchor, """extern const uint8_t *jd_fetch(uint32_t, uint32_t, uint8_t *);
static const uint8_t *jd_router;
""" + anchor)
    data = edit(data, "    if (tb_read(offset, buffer, D * 4)) return -1;",
                """    const uint8_t *weights=jd_fetch(offset,D*4,buffer);
    if (!weights) return fail("dense norm");""")
    data = edit(data, "from_bits(u32(buffer + i * 4))", "from_bits(u32(weights + i * 4))")
    data = edit(data, "    if (tb_read(l->router, buffer, EXPERTS * D * 4)) return -1;",
                """    jd_router=jd_fetch(l->router,EXPERTS*D*4,buffer);
    if (!jd_router) return fail("dense router");""")
    data = edit(data, "const uint8_t *w0 = buffer + e * D * 4;",
                      "const uint8_t *w0 = jd_router + e * D * 4;")
    if "jrt_route(" in data:
        for expr in ("tb_pk_router_pack(&w->matrix,buffer)", "tb_rt_certify(w->bounds,&w->matrix,buffer)",
                     "a=buffer+ids[r]*D*4, *b=buffer+ids[r+1]*D*4"):
            data = edit(data, expr, expr.replace("buffer", "jd_router"))
    return data


def _file(data, rows, size, keep):
    data = edit(data, "struct jn_fragment {", _STORAGE.replace("@SIZE@", str(size))
                .replace("@ROWS@", rows).replace("@KEEP@", str(int(keep))) + "\nstruct jn_fragment {")
    for name in ("jn_transport_grant", "file->read_sectors"):
        call = name + "(file->context,visit->lba,visit->sectors,file->scratch)"
        data = edit(data, call, call.replace("file->scratch",
                    "jd_active ? jd_destination(action->request) : file->scratch"))
    start = data.index("static int jn_step(")
    stop = data.index("memcpy(visit->out+f->offset", start)
    data = data[:start] + edit(data[start:stop], "    case JG_USE:",
                              "    case JG_USE:\n        if (jd_active) return JG_DONE;") + data[stop:]
    data = edit(data, "    if (file == &native && !whole_direct) {", """    if (file == &native && (!whole_direct || jd_active)) {
        if (jd_active) {
            if (!whole_direct || dst!=jd_destination(0) || size!=jd_active->padded ||
                offset!=jd_active->offset-jd_active->offset%SECTOR) {
                failed=true; reading=false; return -1;
            }
            offset=jd_active->offset;
            size=jd_active->useful;
        }""")
    data = edit(data, "read_file(&native, offset, dst, size)", "jd_read(offset,dst,size)")
    data = edit(data, "read_file(&packed, offset, dst, size)", "read_file(&packed, offset, dst, size, &direct)")
    anchor = "int v8_staged_read_at(uint32_t offset, void *dst, size_t size)\n{"
    data = edit(data, anchor, _READ + "\n" + anchor)
    return edit(data, "    bound = false;", """    for (unsigned i=0;i<sizeof jd_ready/sizeof *jd_ready;++i)
        if ((jd_ready[i] || jd_active==jd_extents+i) && !jd_guard(jd_extents+i,false)) return -1;
    memset(jd_ready,0,sizeof jd_ready);
    jd_active=NULL;
    bound = false;""")


_STORAGE = r"""
static _Alignas(64) uint8_t jd_store[@SIZE@];
const volatile unsigned jd_keep=@KEEP@;
static const struct jd_extent { uint32_t offset,useful,start,padded; } jd_extents[]={
@ROWS@
};
static bool jd_ready[sizeof jd_extents/sizeof *jd_extents];
static const struct jd_extent *jd_active;
static unsigned jd_chunks;
static bool jd_guard(const struct jd_extent *e,bool init)
{
    const uint32_t mark=0x4a440000u ^ e->offset;
    uint8_t *p=jd_store+e->start;
    if (init) {
        memcpy(p-4,&mark,4);
        memcpy(p+e->padded,&mark,4);
    }
    return !memcmp(p-4,&mark,4) && !memcmp(p+e->padded,&mark,4);
}
static void *jd_destination(unsigned part)
{
    return jd_store+jd_active->start+part*65536u;
}
bool jd_grant(uint32_t lba,uint32_t sectors,void *ram,void *scratch_base)
{
    if (!jd_active) return ram==scratch_base;
    unsigned used=jd_chunks*65536u;
    if (used>=jd_active->padded || ram!=jd_destination(jd_chunks) ||
        lba!=@LBA@u+jd_active->offset/SECTOR+used/SECTOR) return false;
    unsigned left=(jd_active->padded-used)/SECTOR;
    if (sectors!=(left>128 ? 128 : left)) return false;
    ++jd_chunks;
    return true;
}
""".replace("@LBA@", str(NATIVE_LBA))


_READ = r"""
extern void jd_account(unsigned,unsigned,unsigned);
static int jd_read(uint32_t offset, void *dst, size_t size)
{
    if (!jd_active) return read_file(&native,offset,dst,size,packed.file_bytes ? NULL : &direct);
    struct v8_staged_grant grant={jd_destination(0),jd_active->padded,NULL};
    const void *view=NULL;
    if (offset!=jd_active->offset || size!=jd_active->useful ||
        v8_staged_read_native_view(offset,size,&grant,&view) || view!=dst) {
        failed=true;
        return -1;
    }
    return 0;
}

const uint8_t *jd_fetch(uint32_t offset,uint32_t bytes,uint8_t *fallback)
{
    if (!bound || reading || failed || jd_active) return NULL;
    for (unsigned i=0;i<sizeof jd_ready/sizeof *jd_ready;++i) {
        const struct jd_extent *e=jd_extents+i;
        if (offset!=e->offset || bytes!=e->useful) continue;
        uint8_t *view=jd_store+e->start+offset%SECTOR;
        if (jd_ready[i] && !jd_guard(e,false)) {
            failed=true;
            return NULL;
        }
        if (jd_ready[i] && jd_keep) {
            jd_account(0,0,bytes);
            return view;
        }
        jd_ready[i]=false;
        jd_active=e;
        jd_chunks=0;
        jd_guard(e,true);
        if (v8_staged_read_at(offset,view,bytes) || jd_chunks!=(e->padded+65535u)/65536u ||
            !jd_guard(e,false)) {
            failed=true;
            return NULL;
        }
        jd_account(jd_chunks,e->padded,bytes);
        jd_ready[i]=true;
        jd_active=NULL;
        return view;
    }
    return v8_staged_read_at(offset,fallback,bytes) ? NULL : fallback;
}
"""


def _controller(data):
    marker = "void jn_transport_grant(void *ctx,uint32_t lba,uint32_t sectors,void *ram)"
    data = edit(data, marker, "extern bool jd_grant(uint32_t,uint32_t,void *,void *);\n" + marker)
    data = edit(data, "static void report_ops(", _WATER + _COUNTERS + "\nstatic void report_ops(")
    hook = "static void jl_v6_hook(struct jl_session *s, enum jl_action op)\n{"
    data = edit(data, hook, hook+"\n    jd_sample();")
    data = edit(data, "    if (ctx!=&controller || ram!=scratch.payload) v8c_retain(&controller,267);",
                """    if (ctx!=&controller || !jd_grant(lba,sectors,ram,scratch.payload))
        v8c_retain(&controller,267);""")
    data = edit(data, "    if (!jl_v6_grants()) s->bad=2;",
                "    if (get_memory_size()<0x800000u || !jl_v6_grants()) s->bad=2;")
    anchor = "        jrt_report();" if "        jrt_report();" in data else "        jvx_report(end-1);"
    return edit(data, anchor, anchor + "\n        jd_report(end);")


_WATER = r"""
extern char *__heap_top, *__heap_end, __bss_end[];
extern const volatile unsigned jd_keep;
static unsigned jd_heap, jd_sp=~0u, jd_samples;
static inline void jd_sample(void)
{
    unsigned sp;
    __asm__ volatile ("move %0,$29" : "=r"(sp));
    if (sp<jd_sp) jd_sp=sp;
    unsigned end=(unsigned)(uintptr_t)__heap_end;
    if (end>jd_heap) jd_heap=end;
    ++jd_samples;
}
static void jd_water(void)
{
    debugf(TAG ",WATER,keep=%u,bss=%u,limit=%u,heap=%u,sp=%u,samples=%u\n",
           jd_keep,(unsigned)(uintptr_t)__bss_end,(unsigned)(uintptr_t)__heap_top,
           jd_heap,jd_sp,jd_samples);
}
"""


_COUNTERS = r"""
static struct jd_counts { unsigned reads,hits,fills,chunks,bytes,useful,cold; }
    jd_counts[sizeof clocks/sizeof *clocks];

void jd_account(unsigned chunks,unsigned bytes,unsigned useful)
{
    jd_sample();
    if (phase_index>=sizeof jd_counts/sizeof *jd_counts || controller.failure ||
        !MR_SP_JOINED || v8c_roll.owner!=&controller || v8c_roll.planned_ram ||
        v8c_roll.serial_sectors || v8c_roll.posted!=v8c_roll.joined ||
        controller.armed!=controller.calls || controller.restored!=controller.calls ||
        v8c_roll.grant[0].key || v8c_roll.grant[1].key)
        v8c_retain(&controller,267);
    struct jd_counts *r=jd_counts+phase_index;
    ++r->reads;
    if (chunks) ++r->fills;
    else ++r->hits;
    r->chunks+=chunks;
    r->bytes+=bytes;
    if (chunks) r->cold+=useful;
    else r->useful+=useful;
}

static void jd_report(unsigned end)
{
    for (unsigned i=1;i<end;++i) {
        const struct jd_counts *r=jd_counts+i;
        debugf(TAG ",DENSE,i=%u,reads=%u,hits=%u,fills=%u,chunks=%u,bytes=%u,useful=%u,cold=%u\n",
               i,r->reads,r->hits,r->fills,r->chunks,r->bytes,r->useful,r->cold);
    }
    jd_water();
}
"""

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
