"""Synchronous packed reader with full manifest lookup and compact synthetic ROM."""
from pathlib import Path
import json
import subprocess
import sys

import expert
from expert import dep
from run import HERE, BASE, replace, donor

HEAD = "--head" in sys.argv
WEIGHTS = "--weights" in sys.argv
DIRECT = "--direct" in sys.argv or WEIGHTS
BOUND = "--bound" in sys.argv or DIRECT
ROUTER = "--router" in sys.argv
VALUE = "--value" in sys.argv
DOWN = "--down" in sys.argv
REACQUIRE = "--reacquire" in sys.argv
PROFILE = "--profile" in sys.argv
ORDER = "--order" in sys.argv
FOLD = "--fold" in sys.argv
LEASE = "--lease" in sys.argv
LANDING = "--landing" in sys.argv or LEASE
PAIRS = "--pairs" in sys.argv or FOLD
FANOUT = "--fanout" in sys.argv or REACQUIRE or PROFILE or ORDER or PAIRS
SELECT = "--select" in sys.argv
TRIM = "--trim" in sys.argv or SELECT
CHAIN = "--expert" in sys.argv or TRIM
if sum((VALUE,HEAD,DOWN,CHAIN,FANOUT,LANDING,BOUND,ROUTER))>1 or sum((PROFILE,REACQUIRE,ORDER,PAIRS))>1:
    raise ValueError("select one reader")
TAG, role, count, dep.LENGTH = (
    ("TBLW","weights",64,0) if WEIGHTS else
    ("TBLR","router",24,0) if ROUTER else
    ("TBLD","direct",64,0) if DIRECT else
    ("TBLB","bound",64,0) if BOUND else
    ("TBGC","lease",16,16*28672) if LEASE else
    ("TBGL","landing",16,16*28672) if LANDING else
    ("TBGF","fold",16,16*28672) if FOLD else
    ("TBGI","pairs",16,16*28672) if PAIRS else
    ("TBGO","order",16,16*28672) if ORDER else
    ("TBGP","profile",16,16*28672) if PROFILE else
    ("TBRA","reacquire",16,16*28672) if REACQUIRE else
    ("TBFO","fanout",16,16*28672) if FANOUT else
    ("TBSC","select",28,16*28672+12*27136) if SELECT else
    ("TBST","trim",28,16*28672+12*27136) if TRIM else
    ("TBSE","expert",28,16*28672+12*27136) if CHAIN else
    ("TBSD","down",12,12*27136) if DOWN else
    ("TBSV","value",4,4*52224) if VALUE else
    ("TBSH","head",8,7*65536+45568) if HEAD else
    ("TBSG","gate",16,16*28672))
dep.NAME = "tinybrain_sync_"+role
dep.BUILD = "/Volumes/NVM/T64-build/"+dep.NAME.replace("_","-")+"-20261228"
dep.END = TAG+f",END,cases={count},runs={8 if TRIM else 4},bad=0,drain=1"
LOOKUP = Path("/Volumes/sNVM/agent-work/v8_lookup_generated.h")
LOOKUP_ID = "a252c6b17340ad5032a066a5769344b7724c0efa47ef9baab6a6352afc5955f0"
BAND_PIN = "69ebbe8ee"
GATE_PIN = "07ffca77d709855f88a267441a9991d4c2a6ea31"
GATE_ID = "df0bb1bad6b7f0e4cc06d42c723ae741fc818326067ba9db9dc8a159dc3d1dba"


def original(pin, name):
    return subprocess.check_output(["git", "show", f"{pin}:benchmarks/n64/tinybrain/{name}"],
                                   cwd=HERE, text=True)


def linked_orders():
    """Project the two frozen schedules onto expert 2, retaining its consumers."""
    folder = HERE.parents[3]/"codesign/l1-20261211/cycle-12b-20261212/specialists/redteam/idle-audit-20261228/astra-buffers"
    plans = []
    for filename in ("linked.json","linked-pairs.json"):
        order = json.loads((folder/filename).read_text())
        base = json.loads(Path(order["base"]).read_text())
        e = next(e for e in base["experts"] if e["expert"]==2)
        if order["layer"]!=1 or e["consumers"]!=[dict(position_id=p,rank=0) for p in (0,2)]:
            raise ValueError("shared expert changed")
        index = {}
        for i,r in enumerate(e["requests"]):
            offset = (47781888 if i<8 else 53363712)+28672*(i%8)
            if (r["stage"],r["row_start"],r["image_offset"],r["position_ids"],
                    r["valid_bytes"],r["backing_bytes"])!=(
                    "gate" if i<8 else "up",64*(i%8),offset,[0,2],28416,28672):
                raise ValueError("unexpected band")
            index[r["op_id"]] = i
        plans.append([index[x] for x in order["issue_order"] if x in index])
    if plans != [list(range(16)),[i%2*8+i//2 for i in range(16)]]:
        raise ValueError("solver order changed")
    return "static const uint8_t schedule[2][16]={"+",".join(
        "{"+",".join(map(str,p))+"}" for p in plans)+"};\n"


def value_source(base):
    """Reuse the tested V6R producer and independent A12 oracle outside timing."""
    src = base.source(BASE/"check.c")
    def piece(a,b):
        i = src.index(a)
        return src[i:src.index(b,i)]
    defs = piece("enum { GROUP = 32", "void tb_pk_audit_q8")
    defs += piece("static void value_rows(", "static unsigned check_q8(")
    vector = piece("for (unsigned i = 0; i < COLS; ++i)\n        value_vector",
                   "    if (format == TB_PK_Q8_A8)")
    quant = piece("        for (unsigned g = 0; g < 24; ++g) {\n            float peak",
                  "\n    }\n    if (!tb_pk_prepare(&prepared, format, value_vector")
    oracle = piece("        for (unsigned r = 0; r < ROWS; ++r) {\n            const uint8_t *row = native",
                   "            if (format == TB_PK_Q8_A8)")
    return defs + """
static const uint8_t *produce(unsigned i)
{
    const int limit = 2047;
    """ + vector + quant + """
    value_rows(i);
    pack_band(native, value_band.tile);
""" + oracle + """
    }
    return (const uint8_t *)value_band.tile;
}
"""


def fixture(base, host):
    whole = expert.fixture(base, host)
    src = whole.split("#define DOWN_HALF")[0]
    body = (HERE/"sync_reader.inc").read_text()
    src += "\n#define HEAD_CASE "+str(int(HEAD))+"\n"
    src += "#define VALUE_CASE "+str(int(VALUE))+"\n"
    src += "#define DOWN_CASE "+str(int(DOWN))+"\n"
    src += "#define EXPERT_CASE "+str(int(CHAIN))+"\n"
    src += "#define TRIM_CASE "+str(int(TRIM))+"\n"
    src += "#define SELECT_CASE "+str(int(SELECT))+"\n"
    if VALUE:
        src += value_source(base)
    if host:
        return src + body.split("/* DEVICE */")[0] + "\n#endif\n"
    if FANOUT:
        src += "#define REACQUIRE "+str(int(REACQUIRE))+"\n"
        src += "#define POSITION_CONTROL "+str(int(ORDER))+"\n"
        body = body.split("/* DEVICE */")[0] + (HERE/"fanout.inc").read_text()
    if subprocess.check_output(["zhash", str(LOOKUP)], text=True).split()[0] != LOOKUP_ID:
        raise ValueError("use the measured publisher lookup")
    band = original(BAND_PIN,"v8_band_reader.h")
    # Use a full-backing policy by default. The alternative narrows only
    # the transfer, never the range validation or the sector address.
    band = replace(band, '#include "v8_lookup_generated.h"', LOOKUP.read_text())
    band = replace(band, "buffer, band->padded_bytes))", """buffer,
            compact && !band->payload_in_sector ? band->valid_bytes : band->padded_bytes))""")
    gate = ""
    if FANOUT:
        # Preserve the shared-band loop including token_index and final drain.
        # For the unshared control reread the same extent before consumer 2.
        reader = original(GATE_PIN,"tinybrain.c")
        pos = reader.index("        for (unsigned kind = 0; kind < 2; ++kind) {",reader.index("static int expert("))
        gate = reader[pos:reader.index("    } else\n#endif",pos)]
        gate = replace(gate,"(unsigned)(l - layers)","layer")
        gate = replace(gate,"tb_pk_project(","clock_project(")
        if not ORDER and not PAIRS:
            gate = replace(gate,"                float *out = kind ?","""                if (i && !shared && v8_read_band(packed_reader, packed_base, packed_size,
                                                   &band, buffer, sizeof buffer, &payload))
                        return -1;
                    float *out = kind ?""")
        gate = replace(gate,"        if (!tb_pk_drain", """        runs[used].drain=tbpt_count()-start;
        if (!tb_pk_drain""")
        gate = replace(gate,"            for (unsigned row", """            if (REACQUIRE && kind) legacy_write();
            for (unsigned row""")
        if PAIRS:
            # Both arms execute the same dispatch and differ only by table.
            gate = """        for (unsigned j=0;j<N;++j) {
            unsigned i_band=schedule[variant(used)][j];
            unsigned kind=i_band/8, row=64*(i_band%8);
""" + gate[gate.index("                struct v8_band band;"):]
            gate = replace(gate, "            }\n        }\n        runs[used].drain", "        }\n        runs[used].drain")
            body = replace(body, "#include <rsp.h>", "#include <rsp.h>\n"+linked_orders())
            body = replace(body, "e=3;", "e=2;")
            body = replace(body, "93772+i*56:104674", "93324+i*56:104226")
            body = replace(body, "    shared=REACQUIRE||variant(k);", "    shared=true;")
            body = replace(body, "(unsigned)(REACQUIRE||variant(k))", "1u")
            body = replace(body, "return POSITION_CONTROL && !share ? j%N : j/2;",
                           "return schedule[share][j/2];")
            body = body.replace("band_at(event,shared)", "band_at(event,variant(used))")
            body = replace(body, "!runs[used].t[shared?2*i:event].join", "!runs[used].t[event&~1u].join")
            if FOLD:
                # Use the same paired dispatch for both. The compact arm
                # reuses gate[0:64] only after both consumers have folded.
                gate = replace(gate, "schedule[variant(used)]", "schedule[1]")
                gate = replace(gate, "out + row", "out + (kind || !variant(used) ? row : 0)")
                gate = replace(gate, "        }\n        runs[used].drain",
                               """            if (kind && variant(used)) activate_pair(row,64);
        }
        runs[used].drain""")
                body = replace(body, "return schedule[share]", "return schedule[1]")
                body = replace(body, "static void emit(void)", (HERE/"fanout_fold.inc").read_text()+
                               "\nstatic void emit(void)")
                start = reader.index("        for (int i = 0; i < HIDDEN; ++i) {\n            float a = gate[i];")
                loop = reader[start:reader.index("        jobs[j] = (struct matvec)",start)]
                body = replace(body, "/* NATIVE */", loop.replace("i < HIDDEN", "i < count"))
                body = replace(body, "        for (unsigned j=0;j<EVENTS;++j) {",
                               "        emit_folds(k);\n        for (unsigned j=0;j<EVENTS;++j) {")
                body = replace(body, "+64*(i%8) ||", "+(i<8 && variant(used) ? 0 : 64*(i%8)) ||")
                body = replace(body, "    runs[k].end=tbpt_count()-start;",
                               """    folded[k].drained=tbpt_count()-start;
    if (!variant(k)) activate_pair(0,512);
    runs[k].end=tbpt_count()-start;""")
                start = body.index("        for (unsigned i=0;i<N;++i) for (unsigned j=0;j<64;++j)")
                body = body[:start]+"        if (!check_fold(k,t)) finish_guest(1);\n"+body[body.index("        for (unsigned j=0;j<4;++j)",start):]
    if CHAIN:
        import swiglu
        for name in ("swiglu.h","swiglu.c","swiglu.S","swiglu_embed.S"):
            if subprocess.check_output(["git","show",f"{swiglu.REV}:benchmarks/n64/{BASE.name}/{name}"],
                                       cwd=HERE) != (BASE/name).read_bytes():
                raise ValueError("kernel revision changed: "+name)
        src += base.source(BASE/"swiglu.h")
        src += whole[whole.index("static void activate("):whole.index("/* Independent native-row")]
        body = replace(body, "/* EXPERT */", (HERE/"sync_expert.inc").read_text())
    if role == "gate" or CHAIN:
        # Published after the captures, byte-identical to the measured helper.
        gate = original(GATE_PIN,"v8_gate_path.h")
        if subprocess.check_output(["zhash","-"], input=gate, text=True).split()[0] != GATE_ID:
            raise ValueError("use the measured gate helper")
        gate = replace(gate, '#include "v8_band_reader.h"', "")
        gate = replace(gate, '#include "../tinybrain_packed_kernels/packed_kernels.h"', "")
        gate = replace(gate, "tb_pk_project(", "project_clocked(")
        gate = replace(gate, "tb_pk_drain(", "drain_clocked(")
    dep_src = (HERE/"dependent.inc").read_text()
    timed = (HERE/"timed.inc").read_text()

    def part(s,a,b):
        start=s.index(a)
        return s[start:s.index(b,start)]

    if ROUTER:
        for name in ("router.c","router.h","router.S","router_embed.S"):
            if subprocess.check_output(["git","show",f"71e70f174:benchmarks/n64/{BASE.name}/{name}"],
                                       cwd=HERE) != (BASE/name).read_bytes():
                raise ValueError("router revision changed: "+name)
        src += "#define TB_PK_RT_CLOCK\n"+base.source(BASE/"router.h")
        band = ""
        body = body.split("/* DEVICE */")[0] + (HERE/"router.inc").read_text()
    if BOUND:
        src += "#define DIRECT_CASE "+str(int(DIRECT))+"\n"
        src += "#define CHANGING "+str(int(WEIGHTS))+"\n"
        body = body.split("/* DEVICE */")[0] + (HERE/"bound.inc").read_text()
        if DIRECT:
            body = replace(body,"paired=%u","direct=%u")
            body = replace(body,"(unsigned)paired(k)","(unsigned)direct(k)")
        gate = linked_orders()
        for name in ("v8_async_transport.h","v8_executor.h","v8_live_bind.h","v8_executor.c","v8_live_bind.c"):
            code = original("7b6f171a25c991d8a448d43f5b64989b6dd5a384",name)
            if WEIGHTS and name=="v8_executor.c":
                # Only the immutable, non-staged executor table grows.
                code = replace(code, "g->rams > V8A_SLOTS",
                               "g->rams > (g->staged ? V8A_SLOTS : 64)")
            gate += "\n".join(line for line in code.splitlines() if not line.startswith('#include "v8_'))+"\n"
    if LANDING:
        src += "#define LEASE "+str(int(LEASE))+"\n"
        body = body.split("/* DEVICE */")[0] + (HERE/"landing.inc").read_text()
        gate = linked_orders()
        gate += part((HERE/"fanout_fold.inc").read_text(), "static __attribute__", "static void activate_pair")
        loop = part(original(GATE_PIN,"tinybrain.c"),
                    "        for (int i = 0; i < HIDDEN; ++i) {\n            float a = gate[i];",
                    "        jobs[j] = (struct matvec)")
        gate = replace(gate, "/* NATIVE */", loop.replace("i < HIDDEN", "i < count"))
        oracle = part((HERE/"fanout.inc").read_text(), "        if (!i) {\n            memcpy(vector", "        band_time b=")
        body = replace(body, "/* ORACLE */", oracle)

    clocks = part(timed, "static inline unsigned tbpt_count", "static void finish_guest")
    clocks += part(dep_src,"typedef struct {","static struct {")
    clocks += part(dep_src,"static void restore_pi(", "static void emit(")
    finish = part(timed,"static void finish_guest","    for (unsigned i=0;i<used;")
    finish += "    emit();\n"+part(timed,"    if (bad)\n","static bool timed_prepare")
    finish = replace(finish,"    unsigned final=timing_tuple();","    restore_pi();\n    unsigned final=timing_tuple();")
    finish = replace(finish, "TBPT,END,cases=18,runs=5,bad=0,drain=1",dep.END)
    finish += part(dep_src,"static void observe(","static void post(")
    finish += part(dep_src,"static void join(","static void setup(")
    if PROFILE:
        # Share the TBR4/TBEX timing window and bounded recovery. Hold
        # publisher backing, cache operations and the two consumers fixed.
        window = part(whole, "#define T64_PI_PWD 4", "static void restore_pi(")
        window = replace(window, "k==2 || k==3 || k==4 || k==5", "k==1 || k==2")
        clocks += window.replace("TBEX,", "TBPT,")
        recovery = part(whole, "    /* Never send status", "    unsigned final=timing_tuple();")
        finish = replace(finish, "    restore_pi();\n", recovery)
        body = replace(body, "    shared=REACQUIRE||variant(k);", "    shared=true;")
        body = replace(body, "(unsigned)(REACQUIRE||variant(k))", "1u")
        body = replace(body, '        debugf("TBPT,RUN', '        report_window(k);\n        debugf("TBPT,RUN')
        body = replace(body, "    start=tbpt_count();\n    if (!tb_pk_prepare",
                       """    if (!enter_window(k)) finish_guest(1);
    start=tbpt_count();
    windows[k].enter=start-origin;
    if (!tb_pk_prepare""")
        body = replace(body, "    runs[k].end=tbpt_count()-start;",
                       """    runs[k].end=tbpt_count()-start;
    if (!close_window(k,resets)) finish_guest(1);""")
    main = dep_src[dep_src.index("int main(void)"):]
    main = main.replace("tinybrain_packed_dependent",dep.NAME).replace("tbpd28",TAG.lower()+"28")
    main = main.replace("Packed dependent","Sync "+role)
    for key, value in (("READER",band),("GATE",gate),("CLOCKS",clocks),("FINISH",finish),("MAIN",main)):
        body = replace(body,"/* "+key+" */",value)
    return src+body.replace("TBPT,",TAG+",").replace("tbpt28",TAG.lower()+"28")


if __name__ == "__main__":
    dep.fixture = fixture
    {"build":lambda b:dep.build(b,swiglu=CHAIN,compute_only=BOUND or ROUTER,router=ROUTER),"ares":dep.ares,
     "guest":lambda b:print(fixture(b,False))}[sys.argv[1]](donor())
