"""Bind checked cold chunks to the common action consumer."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def validate_actions(count, rows):
    """Validate the split backend's single landing and one-command protocol."""
    if not isinstance(rows, list) or any(
            type(row) is not list or len(row) != 4 or
            any(type(row[k]) is not int for k in (0, 2, 3)) for row in rows):
        raise ValueError("expected split tuples with integer indices")
    i = 0

    def expect(request, op):
        nonlocal i
        if rows[i:i+1] != [[request, op, request, 0]]:
            raise ValueError(f"split backend cannot execute request {request} {op} at row {i}")
        i += 1

    early = False
    for request in range(count):
        if not early:
            expect(request, "SD_ISSUE")
        for op in ("SD_READY", "PI_ISSUE", "PI_JOIN_RESTORE"):
            expect(request, op)
        early = request+1 < count and rows[i:i+1] == [[request+1, "SD_ISSUE", request+1, 0]]
        if early:
            expect(request+1, "SD_ISSUE")
        for op in ("USE", "RELEASE"):
            expect(request, op)
    for request in range(count):
        expect(request, "KEEP")
    if i != len(rows):
        raise ValueError("extra actions after split KEEP")


def load(path, cold_path, token):
    doc = json.loads(path.read_text())
    cold = json.loads(cold_path.read_text())
    if (doc["schema"] != "tick-split-v1" or doc["image"] != cold["image"]
            or doc["landing"] != cold["landing"] or tuple(doc["landing"]) != token.layout[0]):
        raise ValueError("split image or primary grant differs from checked cold binding")
    groups = {(g["layer"],g["role"]): g for g in cold["groups"]}
    by_id = {}
    for chunk in doc["chunks"]:
        by_id.setdefault(chunk["id"], []).append(chunk)
    arrays = {}
    code = []
    streams = {"attention": ([], []), "head": ([], [])}
    max_carts = 1
    def emit_chunk(chunk, count, rows):
        nonlocal max_carts
        name = "NULL"
        if chunk["backend"] == "split":
            validate_actions(count,rows)
            key = tuple(map(tuple,rows))
            if key not in arrays:
                name = f"js_actions_{len(arrays)}"
                arrays[key] = name
                code.append(f"static const struct jg_action {name}[] = {{")
                code.extend(f"    {{{i},JG_{op},{c},{r},0}}," for i,op,c,r in key)
                code.append("};")
            name = arrays[key]
            max_carts = max(max_carts,count)
        elif chunk["backend"] != "compound" or rows:
            raise ValueError("invalid cold backend or compound actions")
        return name

    for wave in token.waves:
        group = groups[wave.layer,wave.role]
        packets = group["requests"]  # Already checked by joint_cold_schedule.load.
        start = 0
        stream = "head" if wave.role == "head" else "attention"
        entries, indices = streams[stream]
        for chunk in by_id.pop(group["id"], []):
            first, count, rows = (chunk[k] for k in ("first", "count", "actions"))
            if (type(first) is not int or first != start or type(count) is not int
                    or not 0 < count < 256 or first+count > len(packets)):
                raise ValueError(f"bad split coverage of {group['id']} at {start}")
            name = emit_chunk(chunk,count,rows)
            if name != "NULL":
                ranges = sorted((p["cart"],p["cart"]+p["pi_bytes"]) for p in packets[first:first+count])
                if any(r[0] < l[1] for l,r in zip(ranges,ranges[1:])):
                    raise ValueError("aliased or overlapping split cartridge sources")
            base = len(indices)
            indices.extend([len(entries)]*count)
            entries.append(f"    {{{base},{count},{name},{len(rows)}}},")
            start += count
        if start != len(packets):
            raise ValueError(f"incomplete split coverage of {group['id']}")
    if by_id:
        raise ValueError(f"unsupported split groups: {list(by_id)}")
    for name,(chunks,indices) in streams.items():
        if len(chunks) > 65536 or not indices:
            raise ValueError("invalid dense chunk table")
        code.extend([f"static const struct js_chunk js_{name}[] = {{",*chunks,"};",
                     f"static const uint16_t js_{name}_index[] = {{"])
        for i in range(0,len(indices),16):
            code.append("    "+",".join(map(str,indices[i:i+16]))+",")
        code.append("};")
    if "experts" in doc:
        expert_layers = sorted(l for l,role in groups if role=="gate")
        if [g["layer"] for g in doc["experts"]] != expert_layers:
            raise ValueError("expert split layers differ from the checked cold model")
        code.append("#define JS_EXPERT 1")
        layer_tables = []
        for entry in doc["experts"]:
            layer = entry["layer"]
            down = groups[layer,"down"]["requests"]
            packets = sorted((p for role in ("gate","up","down") for p in groups[layer,role]["requests"]),
                             key=lambda p:p["ordinal"])
            fence = down[0]["ordinal"]
            start = 0
            chunks = []
            indices = []
            for chunk in entry["chunks"]:
                first, count, rows = (chunk[k] for k in ("first","count","actions"))
                if (type(first) is not int or first!=start or type(count) is not int
                        or not 0<count<256 or first+count>len(packets) or first<fence<first+count):
                    raise ValueError(f"bad expert split coverage for layer {layer} at {start}")
                name = emit_chunk(chunk,count,rows)
                spans = sorted((p["offset"],p["offset"]+p["pi_bytes"]) for p in packets[first:first+count])
                if any(r[0]<l[1] for l,r in zip(spans,spans[1:])):
                    raise ValueError("overlapping expert cold payloads")
                indices.extend([len(chunks)]*count)
                chunks.append(f"    {{{first},{count},{name},{len(rows)}}},")
                start += count
            if start!=len(packets):
                raise ValueError(f"incomplete expert split coverage for layer {layer}")
            code.extend([f"static const struct js_chunk js_expert_{layer}[] = {{",*chunks,"};",
                         f"static const uint8_t js_expert_index_{layer}[] = {{"+",".join(map(str,indices))+"};"])
            layer_tables.append(f"{{js_expert_{layer},js_expert_index_{layer}}}")
        code.append("static const struct { const struct js_chunk *chunks; const uint8_t *index; } "
                    "js_experts[]={"+",".join(layer_tables)+"};")
    return f"#define JS_CARTS {max_carts}\n"+"\n".join(code)


def apply(unit, source, tables, landing_bytes):
    from resident_frequency_build import edit
    if unit.name != "native.c":
        return source
    source = edit(source,"static int rh_address(",
                  "static unsigned js_committed_prefix(unsigned,unsigned);\nstatic int rh_address(")
    source = edit(source,"*hit ? 308u : rh.visited","*hit ? 308u : js_committed_prefix(1,rh.visited)")
    source = edit(source,"*hit ? RQ_BANDS : j","*hit ? RQ_BANDS : js_committed_prefix(2,j)")
    source = edit(source, "static void jc_cold(int,bool,unsigned,unsigned,unsigned,void *);",
                  """static bool js_cold(struct v8_image_c *,int,bool,unsigned,unsigned,unsigned,void *);
static bool js_release(void);
static void jc_cold(int,bool,unsigned,unsigned,unsigned,void *);""")
    source = edit(source, "    jc_cold(head,hit,lba,source,bytes,ram);",
                  "    if (js_cold(c,head,hit,lba,source,bytes,ram)) return 0;\n"
                  "    jc_cold(head,hit,lba,source,bytes,ram);")
    source = edit(source, "    if (!jc.packet) return;",
                  "    if (js_release()) return;\n    if (!jc.packet) return;")
    runtime = (HERE/"joint_split_schedule.inc").read_text().replace("/* JS_TABLES */",tables)
    source = edit(source, "static void jv_begin(",runtime+"\nstatic void jv_begin(")
    source = edit(source,"    if (!v8c_roll.owner || jv.kind || !MR_SP_JOINED || v8c_hp_pending()",
                  "    if (js.chunk || v8c_roll_split_owned() || !v8c_roll.owner || jv.kind ||\n"
                  "        !MR_SP_JOINED || v8c_hp_pending()")
    source = edit(source,"    v8c_roll_begin_pi(&controller,tbmd_packet(),V8R_SIZE,",
                  f"    v8c_roll_begin_pi(&controller,tbmd_packet(),{landing_bytes}u,")
    if "#define JS_EXPERT 1" in tables:
        start = source.index("static void mr_join(int kind")
        stop = source.index("\n}",start)+2
        original = source[start:stop]
        explicit = original.replace("mr_join(int kind, bool hit, unsigned bytes)",
                                    "mr_join_at(int kind, bool hit, unsigned bytes,unsigned ordinal)")
        explicit = explicit.replace("    ++mr_wave.next;\n","").replace("mr_wave.next","ordinal")
        source = source[:start]+explicit+"""
static void mr_join(int kind,bool hit,unsigned bytes)
{
    mr_join_at(kind,hit,bytes,mr_wave.next);
    ++mr_wave.next;
}
"""+source[stop:]
        source = edit(source,"    jvr_close();\n    if (jvx_ready(batch->expert)) {",
                      """    if (js.chunk && js.kind==4) {
        if (jv.kind || !js.consumed || batch->expert!=js.expert)
            v8c_retain(&controller,276);
    } else jvr_close();
    if (jvx_ready(batch->expert)) {""")
    return (source.replace("TBDL","TBDS").replace("tbdl29","tbds29")
            .replace("5442444c","54424453"))


def controller(source):
    return """#define V8C_ROLL_SPLIT 1
#define V8C_SPLIT_PREPARE dc_prepare
#define V8C_SPLIT_ACCOUNT dc_account
"""+source


# Author · packed-lowering · Codex GPT-6 · trial-r79.1
