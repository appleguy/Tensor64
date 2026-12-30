"""Lower a checked LIST lifecycle capability through the mixed reader."""
import json
from pathlib import Path

from resident_frequency_build import edit

HERE = Path(__file__).resolve().parent


FAST_SD = "step5r2-phase4"


def select_receive(path, description, out, profile):
    """Apply a transport choice to an already supported session."""
    current = load(path, description)
    if profile is None or profile == current.get("sd_receive", "ordinary"):
        return path
    if current["lifetime"] != "handback" or profile not in ("ordinary", FAST_SD):
        raise ValueError("invalid receive clock for this session")
    document = json.loads(path.read_text())
    if profile == "ordinary":
        document["selected"].pop("sd_receive", None)
    else:
        document["selected"]["sd_receive"] = profile
    new = out / "selected-session.json"
    with new.open("x") as stream:
        json.dump(document, stream, indent=2)
    load(new, description)
    return new


def load(path, description):
    doc = json.loads(path.read_text())
    if doc.get("schema") != "tick-session-v1" or doc.get("image") != description["image"]:
        raise ValueError("session capability does not match the deployed image")
    common = dict(bypass="rolling", credits=4, hint=False, switch="drained")
    batch = dict(common, lifetime="batch", ordinary="direct")
    long_session = dict(common, lifetime="handback", ordinary="singleton")
    wide = dict(long_session, credits=8, sd_receive=FAST_SD)
    if (doc["selected"] not in (batch, long_session, dict(long_session, sd_receive=FAST_SD), wide) or
        doc["control"] != batch):
        raise ValueError("unsupported LIST lifecycle envelope")
    return doc["selected"]


def apply(unit, data, policy):
    if unit.name != "native.c":
        return data
    if policy["lifetime"] != "handback":
        raise ValueError("long LIST requires the handback lifecycle")
    if ("static inline void v8c_roll_serial_begin(" not in data or
        "static inline void v8c_roll_boundary(" not in data):
        raise ValueError("long LIST requires the checked FPGA session controller headers")
    if policy.get("sd_receive") == FAST_SD:
        if "V8R_START=0x5d415353u" not in data:
            raise ValueError("controller lacks step5r2 rate selection")
        data = "#define V8C_ROLL_STEP5R2_PHASE4 1\n" + data
    data = "#define V8C_ROLL_SESSION 1\n"+data
    # hp_abort checks the detached PI ticket before ordinary source resolution.
    data = edit(data, "    if (v8c_roll.owner) v8c_retain(c,232);\n    v8c_ahead_expect(c,lba,sectors);",
                "    if (!v8c_roll.owner || v8c_ahead_pending()) v8c_retain(c,232);")
    first = data.index("    uint32_t t=v8c_clock(),selected=t,ready=t;")
    last = data.index("    unsigned code=dc_prepare(", first)
    data = data[:first]+"""    v8c_roll_serial_begin(c,lba,sectors,source,hit);
    uint32_t ready=v8c_clock();
"""+data[last:]
    first = data.index("    v8c_poke(c,V8C_MODE,0x53430006u);",first)
    data = data[:first]+edit(data[first:],"    v8c_poke(c,V8C_MODE,0x53430006u);\n","")
    data = edit(data, """    v8c_poke(c,V8C_MODE,0x53430000u);
    if ((v8c_peek(c,V8C_MODE)>>16)!=0x5b00) v8c_retain(c,109);""",
                """    if (!ok) v8c_retain(c,108);
    v8c_roll_serial_end(c,lba,sectors,source);""")
    data = edit(data, "    c->select_ticks+=selected-t;\n    c->sd_ticks+=ready-selected;\n", "")
    data = edit(data, "    dc_account(code,bytes,clean-ready);\n    if (head>=3)",
                "    dc_account(code,bytes,clean-ready);\n    if (!hit) jvs_bytes+=bytes;\n    if (head>=3)")
    data = edit(data, "static inline int v8_image_c_read_sectors(",
                "static uint64_t jvs_bytes;\nstatic inline int v8_image_c_read_sectors(")
    first = data.index("static void jvr_close(void)")
    last = data.index("static void jvr_begin(", first)
    helpers = (HERE/"joint_session_v8.inc").read_text()
    helpers = edit(helpers, "static uint64_t jvs_bytes;\n", "")
    data = data[:first]+helpers+"""
static void jvr_close(void)
{
    /* The old close was a no-op during resident continuations. An
     * acknowledged rolling prefix is required at transitions only. */
    if (!v8c_roll.owner) return;
    if (!jv.kind) jvs_boundary();
    else if (jv.kind==JV_RING) v8c_retain(&controller,232);
}

"""+data[last:]
    first = data.index("    if (!v8c_roll.owner) {", data.index("static void jvr_begin("))
    end = data.index("\n}", first)
    data = data[:first]+"    if (v8c_roll.owner!=&controller) v8c_retain(&controller,232);"+data[end:]
    data = edit(data, "    sample(0);\n    if (!bad && tb_init", "    if (!bad) jvs_begin();\n    sample(0);\n    if (!bad && tb_init")
    data = edit(data, "    if (v8_image_c_finish(&controller) && !bad)", "    if (v8c_roll.owner) jvs_finish();\n    if (v8_image_c_finish(&controller) && !bad)")
    data = edit(data, "static void sample(unsigned i)\n{", "static void sample(unsigned i)\n{\n    if (v8c_roll.owner) jvs_capture(i);")
    data = edit(data, "        jvr_report(end-1);", "        jvr_report(end-1);\n        if (v8c_roll.close) jvs_report(end);")
    # Diagnostic rolling counters charge completed rolling spans per phase.
    first = data.index("static int jvr_step(")
    last = data.index("static void jvr_report(", first)
    rolling = data[first:last]
    rolling = edit(rolling, "        v8c_roll_ready(&controller,key,lba,sectors,a->cart);",
                "        v8c_roll_ready(&controller,key,lba,sectors,a->cart);\n        count->wait+=v8c_roll.wait-prior;")
    rolling = edit(rolling, "    case JG_SD_ISSUE:\n        v8c_roll_submit(&controller,key,lba,sectors,a->cart);",
                """    case JG_SD_ISSUE: {
        uint64_t prior=v8c_roll.publish;
        v8c_roll_submit(&controller,key,lba,sectors,a->cart);
        count->publish+=v8c_roll.publish-prior;""")
    rolling = edit(rolling, "    case JG_SD_READY: {", "    }\n    case JG_SD_READY: {")
    rolling = edit(rolling, "        v8c_roll_join(&controller,key,lba,sectors,a->cart,ram);",
                """        uint64_t span=v8c_roll.span, wait=v8c_roll.pi_wait;
        uint32_t busy=v8c_roll.busy;
        v8c_roll_join(&controller,key,lba,sectors,a->cart,ram);
        count->span+=v8c_roll.span-span;
        count->pi_wait+=v8c_roll.pi_wait-wait;
        count->busy_join+=v8c_roll.busy-busy;""")
    data = data[:first]+rolling+data[last:]
    return data.replace("TBMS", "TBML").replace("tbms29", "tbml29").replace("54424d53", "54424d4c")

# Author · packed-lowering · Codex GPT-6 · 01a2c091-1523-7861-bdc8-8104ecd2c174 · trial-r79.1
