"""Bind generated role-local attention plans through the ordinary joint reader."""

import json
from pathlib import Path

from joint_placement_v8 import TAG, TARGET
from resident_frequency_build import edit

HERE = Path(__file__).resolve().parent
ARMS = {
    "serial": ("TBJQ", "tbjq29", "tinybrain_joint_attention_serial"),
    "early": ("TBJA", "tbja29", "tinybrain_joint_attention_active"),
}


def apply(unit, data, actions, arm):
    if unit.name == "tinybrain.c":
        return matrix(data)
    if unit.name != "native.c":
        return data

    tag, build_id, target = ARMS[arm]
    data = edit(data, "#ifndef T64_V8_IMAGE_C_HEAD_PI_H",
                "#define V8C_ATTENTION_PI 1\n#ifndef T64_V8_IMAGE_C_HEAD_PI_H")
    if "owner==3)" not in data or "!v8c_hp_ready(lba,sectors,source)" not in data:
        raise ValueError("attention requires FPGA's owner-3 PI controller")
    data = edit(data, "(owner!=9 || dst!=hp_second)",
                "((owner!=9 && owner!=3) || dst!=hp_second)")
    data = edit(data, "JV_DOWN, JV_HEAD };", "JV_DOWN, JV_HEAD, JV_ATTN };")
    start = f"#define JVA_EARLY {int(arm=='early')}\n" + (HERE/"joint_attention_guest.inc").read_text()
    data = edit(data, "static void jv_begin(", start+"\nstatic void jv_begin(")
    data = edit(data, ".catalog=kind==JV_HEAD", ".catalog=kind==JV_HEAD || kind==JV_ATTN")
    data = edit(data, "    struct jv_counts *counts=&jv_counts[rh.phase];",
                "    bool attention=jv.kind==JV_ATTN, head=jv.kind==JV_HEAD;\n"
                "    struct jv_counts *counts=attention ? &jva_counts[rh.phase].traffic : &jv_counts[rh.phase];")
    data = edit(data, "    unsigned lba,sectors;\n    if (!jv_bind(a,&lba,&sectors)) return JG_BAD;",
                """    unsigned lba=0,sectors=0,source=0;
    if (attention) {
        if (a->opcode!=JG_USE && a->opcode!=JG_RELEASE && !jva_key(a,&lba,&sectors,&source))
            return JG_BAD;
    } else if (!jv_bind(a,&lba,&sectors)) return JG_BAD;
    if (head) source=hp_cart(a->request);""")
    data = edit(data, "v8c_hp_pending() || jv.kind==JV_HEAD) return JG_BAD;",
                "v8c_hp_pending() || head || attention) return JG_BAD;")
    for callback in ("start","join"):
        data = edit(data, f"rc=v8c_hp_{callback}(&controller,lba,sectors,hp_cart(a->request),ram);",
                    f"rc=v8c_hp_{callback}(&controller,lba,sectors,source,ram);")
    data = edit(data, "    case JG_PI_ISSUE:\n        if (!MR_SP_JOINED) return JG_BAD;\n        if (jv.kind==JV_HEAD)",
                "    case JG_PI_ISSUE:\n        if (!MR_SP_JOINED) return JG_BAD;\n        if (head || attention)")
    data = edit(data, "    case JG_PI_JOIN_RESTORE:\n        if (jv.kind==JV_HEAD)",
                "    case JG_PI_JOIN_RESTORE:\n        if (head || attention)")
    data = edit(data, "            rh_publish(true,sectors*512u);",
                "            if (head) rh_publish(true,sectors*512u);\n"
                "            else jva_publish(sectors*512u);")
    data = edit(data, "    jv.payload=NULL;\n    if (rc==JG_DONE)", """    if (rc!=JG_DONE && rc!=JG_PAUSE) v8c_retain(&controller,232);
    jv.payload=NULL;
    if (rc==JG_DONE)""")
    data = edit(data, "    } else if (rc!=JG_PAUSE) {\n        v8c_retain(&controller,232);\n    }",
                "    }")
    adapter = (HERE/"joint_attention_matrix.inc").read_text()
    data = edit(data, "bool hp_open(void)", actions+"\n"+adapter+"\nbool hp_open(void)")
    data = edit(data, "        jv_report(end-1);", "        jv_report(end-1);\n        jva_report(end-1);")
    return (data.replace(TAG+",",tag+",").replace(f'"{TAG}"',f'"{tag}"')
            .replace('"tbjp29"',f'"{build_id}"').replace(f'"{TARGET}"',f'"{target}"'))


def matrix(data):
    start=data.index("static int project_matrix(")
    end=data.index("\n}",start)+2
    code=data[start:end]
    code=edit(code, "    for (unsigned row=0;row<rows;row+=64) {",
              """    const bool attention=!down && jva_open(layer,role-V8_ATTN_Q,rows/64u);
    for (unsigned row=0;row<rows;row+=64) {""")
    code=edit(code, ":\n            fetch_projection(", ": attention ? jva_read(row/64u) :\n            fetch_projection(")
    code=edit(code, "            ++measured.attn;", "            if (attention) jva_release();\n            ++measured.attn;")
    code=edit(code, "    ++measured.drains;", "    if (attention) jva_close();\n    ++measured.drains;")
    code=edit(code, "fault:\n    tb_pk_drain", "fault:\n    jva_abort();\n    tb_pk_drain")
    return (data[:start]+"""extern bool jva_open(unsigned,unsigned,unsigned);
extern const void *jva_read(unsigned);
extern void jva_release(void), jva_close(void), jva_abort(void);

bool jva_manifest(unsigned layer,unsigned index,unsigned request,unsigned *lba,unsigned *sectors)
{
    enum v8_role role=V8_ATTN_Q+index;
    struct v8_band band;
    const bool value=role==V8_ATTN_V;
    if (role>V8_ATTN_O || v8_lookup(layer,role,0,request*64u,&band) ||
        band.rows!=64 || band.cols!=D || band.payload_in_sector ||
        band.format!=(value ? V8_Q8_V6R : V8_Q4) ||
        band.valid_bytes!=(value ? 52224u : 28416u) ||
        band.padded_bytes!=((band.valid_bytes+511u)&~511u))
        return false;
    *lba=band.sector;
    *sectors=band.padded_bytes/512u;
    return true;
}
"""+code+data[end:])




def verify_link(nm, witness):
    linked = {}
    for line in nm.splitlines():
        words=line.split()
        if len(words)==4:
            linked[words[-1]]=(int(words[0],16),int(words[1],16))
    landings=[]
    for name in ("buffer","hp_second"):
        start,size=linked[name]
        if start%64 or size<65536:
            raise ValueError(f"invalid linked attention landing: {name}")
        landings.append([start,start+65536])
    one,two=sorted(landings)
    if one[1]>two[0]:
        raise ValueError("linked attention landings overlap")
    if witness and json.loads(witness.read_text())["landings"]!=landings:
        raise ValueError("linked attention landings differ from the solver witness")
    return landings


# Author · packed-lowering · Codex GPT-6 · session ID unavailable · trial-r79
