"""Bind two checked resident-expert action schedules to the ordinary reader."""
from pathlib import Path

from resident_frequency_build import edit

HERE = Path(__file__).resolve().parent
SHAPES = {"gate": 16, "down_q4": 12, "down_half": 12}


def load(path, arm, precision):
    source = path.read_text()
    rows = {}
    for label, count in SHAPES.items():
        name = f"jg_{label}_resident_{arm}"
        parsed = precision.actions_from(source,name)
        if len(parsed)!=4*count:
            raise ValueError(f"{name}: manifest packet count differs")
        rows[label] = precision.warm_rows([list(r) for r in parsed],source,name)
    return rows


def apply(unit, data, rows, arm, *, mixed=False):
    if unit.name=="v8_executor.c" and not mixed:
        data = edit(data, "static enum v8x_result check_op(",
            """extern unsigned v8x_planned_ram(const struct v8x_batch *,const struct v8x_op *,unsigned);

static enum v8x_result check_op(unsigned ram,""")
        data = data.replace("g->ram[op->ram]", "g->ram[ram]")
        data = edit(data, "if (op->ram >= g->rams", "if (ram >= g->rams")
        data = edit(data, "check_op(op, p->layer", "check_op(v8x_planned_ram(b,op,j),op, p->layer")
        return edit(data, "            const void *payload = NULL;",
            """            unsigned ram=v8x_planned_ram(b,op,j);
            if (ram>=g->rams) return V8X_GRANT;
            const void *payload = NULL;""")
    if unit.name!="native.c":
        return data
    if "T64_JOINT_DESCRIPTION_V8" not in data or "v8c_xp_start(" not in data:
        raise ValueError("resident expert PI requires checked V8 description and FPGA detached PI ABI")
    from joint_precision_v8 import action_source
    tables = rows
    if not mixed:
        tables = ""
        for label, stream in rows.items():
            name = f"jvx_{label}"
            tables += action_source(f"static const struct jg_action {name}[] = {{\n}};", stream, name)+"\n"
        slots = ", ".join(str(row[3]) for row in rows["gate"] if row[1]=="USE")
        tables += f"static const uint8_t jvx_gate_ram[] = {{ {slots} }};\n"
    data = edit(data, "#ifndef T64_V8_IMAGE_C_HEAD_PI_H",
                "#define V8C_EXPERT_PI 1\n#ifndef T64_V8_IMAGE_C_HEAD_PI_H")
    data = edit(data, "static void packet_ready(", """static bool v8c_xp_landing(void *ram)
{
#if defined(T64_V8_IMAGE_C_PAGES_H)
    if (v8c_pages_live()) return false;
#endif
    return MR_SP_JOINED && (ram==tbmd_packet() || ram==hp_second);
}

static void packet_ready(""")
    if not mixed:
        data = edit(data, "(owner!=9 && owner!=3)", "(owner!=9 && owner!=3 && owner!=5 && owner!=7)")
    data = edit(data, "JV_DOWN, JV_HEAD, JV_ATTN };", "JV_DOWN, JV_HEAD, JV_ATTN, JV_XGATE, JV_XDOWN };")
    data = edit(data, ".catalog=kind==JV_HEAD || kind==JV_ATTN",
        ".catalog=kind==JV_HEAD || kind==JV_ATTN || kind==JV_XGATE || kind==JV_XDOWN")
    if not mixed:
        decl = "static void jvx_grants(const struct v8x_grant *,struct v8a_ram [2]);\n"
        data = edit(data, "static bool aa_read(void *,",decl+"static bool aa_read(void *,")
        data = edit(data, "    enum v8x_result rc=__real_v8x_execute(p,live,grant,&wrapped,ctx);",
            """    struct v8a_ram ram[2];
        jvx_grants(grant,ram);
        struct v8x_grant matched=*grant;
        matched.ram=ram;
        matched.rams=2;
        enum v8x_result rc=__real_v8x_execute(p,live,&matched,&wrapped,ctx);""")
    checks=(HERE/"joint_horizon_expert.inc").read_text()
    if mixed:
        # The rolling adapter owns the one executor permission dispatch.
        checks = checks[:checks.index("unsigned v8x_planned_ram")] + checks[checks.index("static void jvx_begin("):]
        checks = edit(checks, "jv_begin(kind,rows,count,packets,2);",
                              "jv_begin(kind,rows,count,packets,JVR_PI_RAMS);")
        data = edit(data, "return MR_SP_JOINED && (ram==tbmd_packet() || ram==hp_second);",
                          "return MR_SP_JOINED && (ram==tbmd_packet() || (JVR_PI_RAMS==2 && ram==hp_second));")
    data = edit(data, "static bool jv_bind(", tables+checks+"\nstatic bool jv_bind(")
    data = edit(data, "    if (!mr_wave.active || mr_wave.layer!=jv.layer || jv.expert>=MR_EMPTY ||\n"
                      "        mr_wave.slot_by_expert[jv.expert]<mr_wave.count || a->ram)",
        """    bool gate=jv.kind==JV_GATE || jv.kind==JV_XGATE;
    bool resident=jv.kind==JV_XGATE || jv.kind==JV_XDOWN;
    if (!mr_wave.active || mr_wave.layer!=jv.layer || jv.expert>=MR_EMPTY ||
        (resident ? !jvx_ready(jv.expert) :
         (mr_wave.slot_by_expert[jv.expert]<mr_wave.count || a->ram)))""")
    data = edit(data, "unsigned first=jv.kind==JV_GATE", "unsigned first=gate")
    data = edit(data, "unsigned count=jv.kind==JV_GATE", "unsigned count=gate")
    data = data.replace("    if (jv.kind==JV_GATE) {\n        const struct v8x_op", "    if (gate) {\n        const struct v8x_op")
    data = edit(data, "bool attention=jv.kind==JV_ATTN, head=jv.kind==JV_HEAD;",
        """bool attention=jv.kind==JV_ATTN, head=jv.kind==JV_HEAD;
    bool resident=jv.kind==JV_XGATE || jv.kind==JV_XDOWN;""")
    data = edit(data, "v8c_hp_pending() || head || attention)", "v8c_hp_pending() || head || attention || resident)")
    data = data.replace("if (head || attention) {", "if (head || attention || resident) {")
    for operation in ("start", "join"):
        data = edit(data, f"rc=v8c_hp_{operation}(&controller,lba,sectors,source,ram);",
            f"""rc=resident ? v8c_xp_{operation}(&controller,lba,sectors,ram) :
                        v8c_hp_{operation}(&controller,lba,sectors,source,ram);
            if (rc) return JG_FAULT;""")
    data = edit(data, """            if (rc) return JG_FAULT;
            if (rc) return JG_FAULT;""", """            if (rc) return JG_FAULT;""")
    data = edit(data, "else jva_publish(sectors*512u);", "else if (attention) jva_publish(sectors*512u);")
    data = edit(data, """    if (mr_wave.slot_by_expert[batch->expert]<mr_wave.count)
        return aa_original->read(ctx,batch,op,payload);""", """    if (jvx_ready(batch->expert)) {
        if (!jv.kind) {
            jvx_begin(JV_XGATE,jvx_gate,JV_LEN(jvx_gate),MRD_GATE_PACKETS,mr_wave.layer,batch->expert);
            jv.batch=batch;
        }
        if (jv.kind!=JV_XGATE || jv.batch!=batch) v8c_retain(&controller,232);
        *payload=jv_read(ctx,(unsigned)(op-batch->ops));
        return true;
    }
    if (mr_wave.slot_by_expert[batch->expert]<mr_wave.count)
        return aa_original->read(ctx,batch,op,payload);""")
    data = edit(data, "    if (jv.kind==JV_GATE) {\n        if (op!=jv.batch",
        "    if (jv.kind==JV_GATE || jv.kind==JV_XGATE) {\n        if (op!=jv.batch")
    data = edit(data, """    if (mr_wave.slot_by_expert[expert]<mr_wave.count)
        return fetch(layer,expert,row,cols,format);""", """    if (jvx_ready(expert)) {
        if (!jv.kind) {
            unsigned sectors=down_sectors(layer);
            if (sectors==37)
                jvx_begin(JV_XDOWN,jvx_down_q4,JV_LEN(jvx_down_q4),MRD_DOWN_PACKETS,layer,expert);
            else if (sectors==53)
                jvx_begin(JV_XDOWN,jvx_down_half,JV_LEN(jvx_down_half),MRD_DOWN_PACKETS,layer,expert);
            else v8c_retain(&controller,232);
        }
        if (jv.kind!=JV_XDOWN || jv.expert!=expert) v8c_retain(&controller,232);
        return jv_read(NULL,row/64u);
    }
    if (mr_wave.slot_by_expert[expert]<mr_wave.count)
        return fetch(layer,expert,row,cols,format);""")
    data = edit(data, "if (jv.kind==JV_DOWN) jv_release(NULL);",
                "if (jv.kind==JV_DOWN || jv.kind==JV_XDOWN) jv_release(NULL);")
    data = edit(data, "    if (!jv.pull && a->opcode!=JG_USE",
        "    if (resident) counts=&jvx_counts[rh.phase].traffic;\n"
        "    if (!jv.pull && a->opcode!=JG_USE")
    data = edit(data, "            else if (attention) jva_publish(sectors*512u);",
        """            else if (attention) jva_publish(sectors*512u);
            else {
                struct jvx_phase *x=&jvx_counts[rh.phase];
                x->bytes+=sectors*512u;
                if (jv.kind==JV_XGATE) {
                    ++x->gate;
                    ++current.reads;
                } else if (sectors==37) ++x->down_q4;
                else ++x->down_half;
            }""")
    data = edit(data, "        jva_report(end-1);",
                "        jva_report(end-1);\n        jvx_report(end-1);")
    if mixed:
        data = edit(data, "jvx_gate,JV_LEN(jvx_gate)", "mx_hit_gate[mr_wave.layer].rows,mx_hit_gate[mr_wave.layer].n")
        data = edit(data, """            unsigned sectors=down_sectors(layer);
            if (sectors==37)
                jvx_begin(JV_XDOWN,jvx_down_q4,JV_LEN(jvx_down_q4),MRD_DOWN_PACKETS,layer,expert);
            else if (sectors==53)
                jvx_begin(JV_XDOWN,jvx_down_half,JV_LEN(jvx_down_half),MRD_DOWN_PACKETS,layer,expert);
            else v8c_retain(&controller,232);""", """            jvx_begin(JV_XDOWN,mx_hit_down[layer].rows,mx_hit_down[layer].n,MRD_DOWN_PACKETS,layer,expert);""")
        return data
    tag = {"serial":"TBXR","early":"TBXE"}[arm]
    return data.replace("TBJA,",tag+",").replace('"TBJA"',f'"{tag}"').replace('"tbja29"',f'"{tag.lower()}29"')


# Author · packed-lowering · Codex GPT-6 · 01a2c091-1523-7861-bdc8-8104ecd2c174 · trial-r79.1
