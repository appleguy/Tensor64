"""Replay original V6 Think Q8_0 on Flux, reading the model in place."""
import argparse
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys

from active_experts import REVISION
from codesign.event_sim.v6_lossless import MODEL_BLOB, MODEL_BYTES, MODEL_FILE

HERE = Path(__file__).resolve().parent
N64 = HERE.parent
PIN = "250e66c10"
MODEL = ("/mnt/d/t64/hf/hub/models--nkthebass--tinybrainbot-360m-a75m-v6-think/"
         f"snapshots/{REVISION}/{MODEL_FILE}")


def native(name):
    src = subprocess.check_output(
        ["git","-C",str(N64),"show",f"{PIN}:benchmarks/n64/tinybrain/{name}"], text=True)
    # The unused packed includes remain behind their existing feature guards.
    names = {"tinybrain.h","vocab.h"}
    return re.sub(r'^#include "([^"]+)"$',
                  lambda m: native(m[1]) if m[1] in names else m[0],src,flags=re.M)


def binding(doc):
    assert (doc["schema"],doc["model"],doc["revision"],doc["image"],doc["status"])==(
        "tick-precision-v1","V6",REVISION,MODEL_BLOB,"host_only")
    t = doc["tensor"]
    assert (t["name"],t["dims"],t["kind"],t["file_bytes"])==(
        "blk.0.attn_q.weight",[768,768],8,MODEL_BYTES)
    p,q = doc["packets"]
    for row,packet in enumerate((p,q)):
        assert packet["offset"]==t["offset"]+row*packet["valid_bytes"]
        assert packet["row"]==64*row and packet["rows"]==64 and packet["cols"]==768
        assert packet["valid_bytes"]==64*(768//32)*34
        assert packet["sector"]*512+packet["pi_offset"]==packet["offset"]
        assert packet["sectors"]*512==packet["padded_bytes"]
        assert packet["pi_offset"]+packet["valid_bytes"]<=packet["padded_bytes"]
        assert packet["pi_source_offset"]==0 and packet["pi_bytes"]==packet["padded_bytes"]
        assert packet["assembly_skip"]==row*512
        assert packet["assembly_bytes"]==packet["padded_bytes"]-packet["assembly_skip"]
    assert p["padded_bytes"]==q["padded_bytes"] and p["sector"]+p["sectors"]==q["sector"]+1
    values = [f'Q8_Q_FIRST={p["offset"]}',f'Q8_Q_PADDED={p["padded_bytes"]}',
              f'Q8_Q_SKIP={p["pi_offset"]}',f'Q8_CART_SECOND={p["padded_bytes"]}']
    return "enum { "+",".join(values)+" };\n"


def actions(doc):
    arms = []
    for arm,name in enumerate(("one","two"),1):
        data = doc["arms"][name]
        assert data["ram"]==[[r*65536,(r+1)*65536] for r in range(arm)]
        extent = doc["packets"][0]["padded_bytes"]
        assert data["cart"]==[[0,extent],[extent,extent*2]]
        rows = []
        for request,op,cart,ram in data["actions"]:
            assert request in (0,1) and request==cart and 0<=ram<arm
            assert op in ("PI_ISSUE","PI_JOIN_RESTORE","USE","RELEASE")
            rows.append(f"{{{request},JG_{op},{cart},{ram},0}},")
        arms.append(f"static const struct jg_action q8_{name}[]={{"+ "".join(rows)+"};")
    return "\n".join(arms)


def translation_unit(defs, reader, arm_tables, entry, features=""):
    consumer = (N64/"tinybrain_staged_native/joint_guest_consumer.h").read_text()
    abi = (HERE/"joint_guest.h").read_text()
    adapter = (HERE/"joint_precision_q8_host.inc").read_text()
    adapter = adapter.replace("/* Q8_FULL_READER */", reader)
    return (features+'#include <stdio.h>\n'+consumer.replace('#include "joint_guest.h"',abi)
            +native("prompts.h")+adapter.replace("/* Q8_NATIVE_DECODER */",native("tinybrain.c"))
            .replace("/* Q8_BINDING */",defs)+native("vocab.c")+arm_tables+entry)


def bundle(doc):
    if "windows" in doc:
        from q8_projection_binding import emit
        if (doc["schema"],doc["model"],doc["revision"],doc["image"],doc["status"])!=(
            "tick-precision-v1","V6",REVISION,MODEL_BLOB,"host_only"):
            raise ValueError("full Q8 export differs from pinned native model")
        if (doc["tensor"]["name"],doc["tensor"]["file_bytes"])!=(
            "blk.0.attn_q.weight",MODEL_BYTES):
            raise ValueError("full Q8 export has a different tensor")
        defs,data=emit(doc)
        reader=(HERE/"q8_projection_runtime.inc").read_text().replace("/* Q8_WINDOWS */",data)
        arm_tables=""
        entry="""
int main(int argc,char **argv) {
    assert(argc==2 && (q8_model=fopen(argv[1],"rb")));
    assert(!fseek(q8_model,0,SEEK_END) && ftell(q8_model)==TB_GGUF_BYTES);
    q8_reference();
    puts("ARM,one");
    q8_arm(NULL,0,1);
    puts("ARM,two");
    q8_arm(NULL,0,2);
    q8_projection_fault();
    q8_failure();
    return fclose(q8_model)!=0;
}
"""
    else:
        defs=binding(doc)
        reader=""
        arm_tables=actions(doc)
        entry="""
int main(int argc,char **argv) {
    assert(argc==2 && (q8_model=fopen(argv[1],"rb")));
    assert(!fseek(q8_model,0,SEEK_END) && ftell(q8_model)==TB_GGUF_BYTES);
    puts("ARM,one");
    q8_arm(q8_one,Q8_LENGTH(q8_one),1);
    puts("ARM,two");
    q8_arm(q8_two,Q8_LENGTH(q8_two),2);
    q8_failure();
    return fclose(q8_model)!=0;
}
"""
    return translation_unit(defs, reader, arm_tables, entry)


FLUX = """
import os,subprocess,sys
obj=os.memfd_create('precision-v6-object')
exe=os.memfd_create('precision-v6-exe')
subprocess.run(['gcc','-std=c11','-O3','-ffp-contract=off','-fno-fast-math',
                '-pipe','-xc','-c','-','-o',f'/proc/self/fd/{obj}'],
               stdin=sys.stdin,pass_fds=(obj,),check=True)
subprocess.run(['gcc',f'/proc/self/fd/{obj}','-lm','-o',f'/proc/self/fd/{exe}'],
               pass_fds=(obj,exe),check=True)
path=f'/proc/self/fd/{exe}'
symbols=subprocess.check_output(['nm','-n','-S',path],pass_fds=(exe,),text=True)
for line in symbols.splitlines():
    if line.split()[-1] in ('q8_read_at','q8_cb','q8_ram','q8_cart','buffer'):
        print('HOSTELF,'+line,flush=True)
assembly=subprocess.check_output(['objdump','-d','--disassemble=q8_read_at',path],
                                 pass_fds=(exe,),text=True)
for line in assembly.splitlines():
    if '<q8_read_at>:' in line or '%rsp' in line and ('sub' in line or 'add' in line):
        print('HOSTFRAME,'+line.strip(),flush=True)
subprocess.run([path,sys.argv[1]],pass_fds=(exe,),check=True)
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan",type=Path)
    parser.add_argument("log",type=Path)
    parser.add_argument("--control",type=Path)
    args = parser.parse_args()
    doc = json.loads(args.plan.read_text())
    if "windows" in doc and not args.control:
        parser.error("full projection requires the existing control trace")
    command = "python3 -c "+shlex.quote(FLUX)+" "+shlex.quote(MODEL)
    trace = subprocess.check_output(
        ["fleet-ssh","-C","/mnt/d/t64","flux",command],input=bundle(doc),text=True)
    args.log.write_text(trace)
    if "windows" in doc:
        from q8_projection_binding import check
        check(trace,doc,args.control.read_text())
        return
    one,two = trace.split("ARM,two\n")
    rows = lambda stream,key: [row for row in stream.splitlines() if row.startswith(key+",")]
    assert rows(one,"ROUTE")==rows(two,"ROUTE") and len(rows(one,"ROUTE"))==168
    assert rows(one,"DONE")==rows(two,"DONE")
    pi_one,pi_two = (rows(s,"PI") for s in (one,two))
    assert len(pi_one)==len(pi_two)==2
    assert [r.split(",")[:5] for r in pi_one]==[r.split(",")[:5] for r in pi_two]
    assert pi_one[0]==pi_two[0] and pi_one[1].split(",")[-1]!=pi_two[1].split(",")[-1]
    print(*rows(one,"DONE"),*pi_one,*pi_two,*rows(two,"FAULT"),sep="\n")


if __name__=="__main__":
    if sys.argv[1:2] == ["session"]:
        import q8_session
        q8_session.main(sys.modules[__name__], sys.argv[2:])
    else:
        main()

# Author · packed-lowering · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
