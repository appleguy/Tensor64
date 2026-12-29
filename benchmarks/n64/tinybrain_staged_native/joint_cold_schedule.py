"""Lower solver-declared cold fills using the common consumer and existing LIST callback."""
import json
from pathlib import Path

from head_pi_resident_build import COLD_LOOP
from joint_whole_schedule import NATIVE_OPS
from resident_frequency_build import edit

HERE = Path(__file__).resolve().parent


def load(path, description, token):
    doc = json.loads(path.read_text())
    if (doc["schema"] != "tick-whole-v1" or doc["image"] != description["image"]
            or tuple(doc["landing"]) != token.layout[0]):
        raise ValueError("cold fill has a different image or primary grant")
    layers = description["expert_layers"]
    if doc["borrow"] != [dict(layer=x["layer"],group=f'experts.{x["layer"]}.bypass')
                         for x in layers]:
        raise ValueError("cold bypass must use the current rolling miss template")
    inputs = {}
    for g in doc["groups"]:
        key = g["layer"],g["role"]
        if key in inputs or g["kind"] != "cold" or g["mode"] != "fill":
            raise ValueError(f"invalid cold group {key}")
        inputs[key] = g["requests"]

    arrays = {}
    code = []
    def add(req, ordinal, lba, cart, valid, padded, offset=None):
        expected = [[0,op,0,0] for op in (*NATIVE_OPS, "KEEP")]
        if ([req[k] for k in ("ordinal", "lba", "cart", "valid_bytes", "pi_bytes", "ram", "skip")]
                != [ordinal,lba,cart,valid,padded,None,0]
                or padded != req["sectors"]*description["sector_bytes"]
                or padded > doc["landing"][1]-doc["landing"][0]
                or (offset is not None and req["offset"] != offset)
                or req["actions"] != expected or req["cart_ack"] != "PI_JOIN_RESTORE"
                or req["publish_after"] != "KEEP"):
            raise ValueError(f'unsupported cold packet {req["id"]}')
        key = tuple(map(tuple,req["actions"]))
        if key not in arrays:
            name = f"jc_actions_{len(arrays)}"
            arrays[key] = name
            code.append(f"static const struct jg_action {name}[] = {{")
            code.extend(f"    {{{i},JG_{op},{c},{r},0}}," for i,op,c,r in key)
            code.append("};")
        return f"    {{{lba or 0}u,{cart or 0}u,{padded}u,{arrays[key]},{len(key)}}},"

    def table(name, rows):
        rows = list(rows)
        code.extend([f"static const struct jc_packet {name}[] = {{",*rows,"};"])
        return f"{{{name},{len(rows)}}}"

    dense = []
    # Dense packet authority comes from the checked resident token binding.
    for visit in token.waves[:-1]:
        packets = inputs.pop((visit.layer, visit.role))
        for i,(req,p) in enumerate(zip(packets,visit.packets,strict=True)):
            lba,source,padded,valid,row,_ = p
            if req["row"] != row:
                raise ValueError("cold attention row differs from the checked token binding")
            dense.append(add(req,i,lba,source,valid,padded))
    attn = table("jc_attn_packets",dense)
    head = table("jc_head_packets",(
        add(req,i,p[0],p[1],p[3],p[2])
        for i,(req,p) in enumerate(zip(inputs.pop((-1,"head")),token.waves[-1].packets,strict=True))
    ))
    experts = []
    for layer in layers:
        rows = []
        sequential = {}
        index = layer["layer"]
        for role in layer["roles"]:
            for req in inputs.pop((index,role)):
                i = req["ordinal"]
                if i in sequential or req["role"] != role:
                    raise ValueError("duplicate or inconsistent cold expert ordinal")
                sequential[i] = req
        for i, p in enumerate(layer["packets"]):
            req = sequential.pop(i)
            shape = layer["roles"][p["role"]]
            if req["row"] != p["row"] or req["role"] != p["role"]:
                raise ValueError("cold expert role/row mismatch")
            rows.append(add(req,i,None,None,shape["valid_bytes"],shape["padded_bytes"],p["offset"]))
        if sequential:
            raise ValueError("extra expert packets")
        experts.append(table(f"jc_expert_{index}",rows))
    if inputs:
        raise ValueError("unexpected cold groups")
    code.extend((f"static const struct jc_stream jc_attention={attn},jc_head={head};",
                 "static const struct jc_stream jc_expert[]={"+",".join(experts)+"};"))
    return "\n".join(code)


def apply(unit, source, tables):
    if unit.name=="native.c":
        source = edit(source, "static uint64_t jvs_bytes;\nstatic inline int v8_image_c_read_sectors(",
                      """static void jc_cold(int,bool,unsigned,unsigned,unsigned,void *);
static bool jc_restored(void);
static uint64_t jvs_bytes;
static inline int v8_image_c_read_sectors(""")
        source = edit(source, "    v8c_roll_serial_begin(c,lba,sectors,source,hit);",
                      "    jc_cold(head,hit,lba,source,bytes,ram);\n    v8c_roll_serial_begin(c,lba,sectors,source,hit);")
        source = edit(source,"    if (head>=3) mr_join(head,hit,bytes);",
                      "    bool deferred=jc_restored();\n    if (!deferred && head>=3) mr_join(head,hit,bytes);")
        source = edit(source,"    if (head==1) rh_publish(hit,bytes);","    if (!deferred && head==1) rh_publish(hit,bytes);")
        source = edit(source,"    if (head==2) {\n        ++rq.visited;","    if (!deferred && head==2) {\n        ++rq.visited;")
        runtime = (HERE/"joint_cold_schedule.inc").read_text().replace("/* JC_TABLES */",tables)
        source = edit(source,"static void jv_begin(",runtime+"\nstatic void jv_begin(")
        source = edit(source,"void jv_finish(void)\n{","void jv_finish(void)\n{\n    if (jc.packet) v8c_retain(&controller,232);")
        source = edit(source,"    if (!aa_original->release(ctx,op)) return false;",
                             "    if (!aa_original->release(ctx,op)) return false;\n    jc_release();")
        return edit(source,"void jv_down_release(void) {","void jv_down_release(void) { jc_release();")
    if unit.name=="tinybrain.c":
        source = edit(source,"extern void hp_release(void), hp_close(void), hp_abort(void);",
                             "extern void hp_release(void), hp_close(void), hp_abort(void), jc_release(void);")
        source = edit(source,"            if (attention) jva_release();",
                             "            if (attention) jva_release(); else jc_release();")
        cold = "\n".join("    "+line for line in COLD_LOOP.splitlines())
        return edit(source,cold,cold.replace("        ++measured.heads;","        jc_release();\n        ++measured.heads;"))
    return source
