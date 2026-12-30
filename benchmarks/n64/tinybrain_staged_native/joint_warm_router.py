"""Lower one whole-reader router choice. The prefill and packed readers stay unchanged."""
from dataclasses import dataclass

from joint_precision_v8 import symbols
from resident_frequency_build import edit

TRANSPORT = "118033f1f14ed36e8cc05733f574899c4e13c1a1"
NATIVE_LBA = 15668224
PADDED = 145 * 512


def landing(nm):
    """Return the proposed native extent inside the linked core buffer."""
    linked = symbols(nm)
    if "buffer" not in linked:
        raise ValueError("warm router requires linked buffer")
    base, end = linked["buffer"]
    if base % 64 or not 0x80000400 <= base < base + PADDED <= end <= 0x80800000:
        raise ValueError("warm router padded extent outside linked buffer")
    return [base, base + PADDED]


@dataclass(frozen=True)
class WarmRouter:
    direct: bool
    steps: int
    grant: tuple

    def verify(self, nm):
        expected = landing(nm)
        if self.grant and list(self.grant) != expected:
            raise ValueError("warm router grant differs from linked buffer")
        linked = symbols(nm)
        for name, size in (("jr_rows", 12*8), ("jr_layers", 4)):
            span = linked.get(name)
            if span is None or span[1]-span[0] != (self.steps+2)*size:
                raise ValueError("warm router observation capacity mismatch")

    def apply(self, unit, data):
        if unit.name == "tinybrain.c":
            return _core(data)
        if unit.name == "v8_staged_file.c":
            return _file(data)
        if unit.name == "native.c":
            return _controller(data, self.direct, self.steps)
        return data


def offer(kernel, requested, link, sizing):
    """Use the actual sizing link. The prefill workspace is a separate offer."""
    spec = kernel["warm_router"]
    if not isinstance(spec, dict):
        raise ValueError("invalid warm router offer")
    result = dict(kernel)
    if not sizing:
        nm = link.read_text()
        if spec.get("mode") == "view":
            grant = landing(nm)
            if "grant" in spec and (spec["grant"] != grant or
                                    any(type(x) is not int for x in spec["grant"])):
                raise ValueError("warm router grant differs from sized buffer")
            result["warm_router"] = dict(spec, grant=grant)
        projection = list(symbols(nm).get("projection_input", ()))
        if projection and requested.get("router_grant") == projection:
            result["router_grant"] = projection
    return result


def bind(spec, *, cap, sizing, nm=None):
    if not isinstance(spec, dict) or spec.get("mode") not in ("view", "copy"):
        raise ValueError("unknown warm router mode")
    direct = spec["mode"] == "view"
    keys = {"mode", "steps"}
    if direct and not sizing:
        keys.add("grant")
    if set(spec) != keys:
        raise ValueError("warm router grant required only on final view")
    if type(spec["steps"]) is not int or spec["steps"] != cap or cap < 1:
        raise ValueError("warm router step cap disagrees with workload")
    grant = spec.get("grant", [])
    if "grant" in spec and (not nm or grant != landing(nm) or any(type(x) is not int for x in grant)):
        raise ValueError("warm router grant differs from sized buffer")
    return WarmRouter(direct, cap, tuple(grant))


def trace_input(unit, data):
    """Adapt the pinned five-argument callbacks to the shared read-clock pass."""
    if unit.name == "v8_staged_file.c":
        for name, grant in (("native", "packed.file_bytes ? NULL : &direct"), ("packed", "&direct")):
            call = f"read_file(&{name}, offset, dst, size"
            data = edit(data, call+", "+grant+")", call+")")
    return data


def _core(data):
    # The score pointer has the same sector residue in both arms. Expert 21
    # straddles the join, so report its actual score and the ordered top four.
    route = "static void route(struct token_state *s) {"
    data = edit(data, route, """extern unsigned jr_begin(unsigned, unsigned, void *);
extern void jr_finish(unsigned, unsigned);
static unsigned jr_skip, jr_y;
""" + route)
    data = edit(data, "const uint8_t *w0 = buffer + e * D * 4;",
                "const uint8_t *w0 = buffer + jr_skip + e * D * 4;")
    data = edit(data, "        weights[e + 1] = y1;", """        weights[e + 1] = y1;
        if (e==20 && jr_skip) __builtin_memcpy(&jr_y, &y1, 4);""")
    data = edit(data, "    if (tb_read(l->router, buffer, EXPERTS * D * 4)) return -1;", """    _Static_assert(sizeof buffer>=74240 && EXPERTS*D*4==73728, "router view");
    jr_skip=jr_begin(layer,l->router,buffer);
    if (tb_read(l->router, buffer+jr_skip, EXPERTS * D * 4)) return -1;""")
    return edit(data, "        else route(&tile[t]);", """        else route(&tile[t]);
        if (jr_skip) {
            if (jrt || count!=1) return fail("router view phase");
            unsigned ids=0;
            for (int r=0; r<SELECTED; ++r) ids=(ids<<5)|tile[t].ffn.ids[r];
            jr_finish(ids,jr_y);
            jr_skip=0;
        }""")


def _file(data):
    data = edit(data, "struct jn_fragment {", "extern unsigned char *jr_view;\nstruct jn_fragment {")
    for name in ("jn_transport_grant", "file->read_sectors"):
        call = name + "(file->context,visit->lba,visit->sectors,file->scratch)"
        data = edit(data, call, call.replace("file->scratch",
                    "jr_view ? jr_view + action->request*65536u : file->scratch"))
    # Skip the copy and any copy-clock hooks together.
    start = data.index("static int jn_step(")
    end = data.index("memcpy(visit->out+f->offset", start)
    use = "    case JG_USE:"
    data = data[:start] + edit(data[start:end], use,
                              use+"\n        if (jr_view) return JG_DONE;") + data[end:]
    # The native view API validates the rounded grant. Use the original useful
    # offset and length to find the two previously planned native requests.
    data = edit(data, "    if (file == &native && !whole_direct) {", """    if (file == &native && (!whole_direct || jr_view)) {
        if (jr_view) {
            if (!whole_direct || dst!=jr_view || size!=74240) {
                failed=true; reading=false; return -1;
            }
            offset+=224; size=73728;
        }""")
    data = edit(data, "read_file(&native, offset, dst, size)", "jr_read(offset,dst,size)")
    data = edit(data, "read_file(&packed, offset, dst, size)", "read_file(&packed, offset, dst, size, &direct)")
    marker = "int v8_staged_read_at(uint32_t offset, void *dst, size_t size)\n{"
    return edit(data, marker, """static int jr_read(uint32_t offset, void *dst, size_t size)
{
    if (jr_view) {
        struct v8_staged_grant grant={jr_view,74240,NULL};
        const void *view=NULL;
        if (dst!=jr_view+224 || size!=73728 || offset%512!=224 ||
            v8_staged_read_native_view(offset,size,&grant,&view) || view!=dst) {
            failed=true; return -1;
        }
        return 0;
    }
    return read_file(&native, offset, dst, size, packed.file_bytes ? NULL : &direct);
}
""" + marker)


def _controller(data, direct, steps):
    marker = "void jn_transport_grant(void *ctx,uint32_t lba,uint32_t sectors,void *ram)"
    data = edit(data, marker, f"""
unsigned char *jr_view;
static unsigned char *jr_base;
static unsigned jr_lba, jr_n;
static const volatile unsigned jr_direct={int(direct)};
static struct jr_row {{ unsigned ids, y; }} jr_rows[{steps+2}][12];
static unsigned jr_layers[{steps+2}];
""" + marker)
    data = edit(data, "    if (ctx!=&controller || ram!=scratch.payload) v8c_retain(&controller,267);",
                """    if (ctx!=&controller) v8c_retain(&controller,267);
    if (jr_base) {
        if (jr_n>=2 || lba!=jr_lba+128*jr_n || sectors!=(jr_n ? 17u : 128u) ||
            ram!=(jr_view ? jr_view+65536*jr_n : (void *)scratch.payload))
            v8c_retain(&controller,267);
        ++jr_n;
    } else if (ram!=scratch.payload) v8c_retain(&controller,267);""")
    # Even when it aliases packet A this is a native read, never a packed hit.
    data = edit(data, "unsigned slot=ram==hp_second ?", "unsigned slot=jr_view ? 2 : ram==hp_second ?")
    report = "        jpa_report(end);" if "        jpa_report(end);" in data else "        jrt_report();"
    data = edit(data, report, report + r"""
        for (unsigned p=2;p<end;++p)
            for (unsigned l=0;l<jr_layers[p];++l)
                debugf(TAG ",RVIEW,i=%u,l=%u,direct=%u,ids=%u,row21=%u\n",
                       p,l,jr_direct,jr_rows[p][l].ids,jr_rows[p][l].y);""")
    return data + """
static void jr_idle(void)
{
    if (!MR_SP_JOINED || v8c_roll.posted!=v8c_roll.joined ||
        v8c_roll.grant[0].key || v8c_roll.grant[1].key || controller.failure)
        v8c_retain(&controller,267);
}
unsigned jr_begin(unsigned layer,unsigned offset,void *base)
{
    if (rh.phase==1) return 0;
    jr_idle();
    if (rh.phase<2 || rh.phase>=sizeof jr_layers/sizeof *jr_layers || jr_base || layer>=12 || jr_layers[rh.phase]!=layer ||
        base!=tbmd_packet() || offset%512!=224) v8c_retain(&controller,267);
    jr_base=base; jr_view=jr_direct ? base : NULL;
    jr_n=0; jr_lba=JR_NATIVE_LBAu+offset/512;
    return 224;
}
void jr_finish(unsigned ids,unsigned y)
{
    jr_idle();
    if (!jr_base || jr_n!=2) v8c_retain(&controller,267);
    jr_rows[rh.phase][jr_layers[rh.phase]++]=(struct jr_row){ids,y};
    jr_view=jr_base=NULL;
}
""".replace("JR_NATIVE_LBA", str(NATIVE_LBA))


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
