#!/usr/bin/env python3
"""Independent opt-in G3 RSP head builder; changes only its run directory.

Flags: --mode=off, --mode=softmax (rung A), --mode=fused (rung B).
For rung C (--mode=norm-quant), fail safely until numeric contract exists.
Uses already-staged SFT-A source+assets; does not call SC64 or model servers.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

LANE=Path(__file__).resolve().parent
ROOT=LANE.parents[1]
BASE=ROOT/"codesign/binding_chain_750/lever2/rom-off/g5l2"
CORE="benchmarks/n64/e2e_decoder_v1"
SOURCE=BASE/"source"
PINNED=BASE/"manifest.json"
TOOLCHAIN=Path("/Users/tech/.local/share/n64-toolchain")

ANCHOR='''            memset(s->wcodes + h * E_CTX + n, 0, (E_CTX - n) * sizeof(s->wcodes[0]));
        }
        if (be->sync_out) be->sync_out(be->ctx, s->wcodes, sizeof(s->wcodes));'''
REPLACE='''            memset(s->wcodes + h * E_CTX + n, 0, (E_CTX - n) * sizeof(s->wcodes[0]));
            g3_head_ref ref;
            if (!g3_head_fixed_ref(s->kdots+h*E_CTX,ks,vs,s->qscale[h],n,&ref)) return false;
            s->wscale[h]=ref.value_scale;
            for (unsigned t=0;t<E_CTX;t++)
                s->wcodes[h*E_CTX+t]=(int16_t)ref.codes[t];
        }
        if (be->sync_out) be->sync_out(be->ctx, s->wcodes, sizeof(s->wcodes));'''

def once(blob:str, old:str, new:str) -> str:
    count=blob.count(old)
    if count!=1:raise RuntimeError(f"source drift: expected one {old[:80]!r}, found {count}")
    return blob.replace(old,new,1)
def sha(path:Path)->str:return hashlib.sha256(path.read_bytes()).hexdigest()
def call(args,**kw):
    print("VERIFY:",' '.join(str(a) for a in args),flush=True)
    subprocess.run(args,check=True,**kw)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode",choices=["off","softmax","fused","norm-quant"],required=True)
    ap.add_argument("--build-rom",action="store_true")
    ap.add_argument("--build-host",action="store_true")
    ap.add_argument("--out",type=Path,default=None)
    a=ap.parse_args()
    if a.mode=="norm-quant":
        raise SystemExit("INCOMPLETE: RSP norm/activation-quantize numeric and ABI contract not validated")
    out=(a.out or LANE/"variants"/a.mode).resolve()
    if out.exists():raise SystemExit(f"Refusing to clobber existing variant: {out}")
    out.mkdir(parents=True)
    source=out/"source"
    shutil.copytree(SOURCE,source,symlinks=True)
    cdir=source/CORE
    baseline_src={x:sha(cdir/x) for x in ("rsp_attention_kv.S","g3_attention_pipeline.h","e2e_core.c","main.c")}
    if a.mode!="off":
        # Stager is version-controlled and never edits the canonical overlay.
        from stage_head import stage
        stage(cdir/"rsp_attention_kv.S")
        shutil.copyfile(LANE/"g3_rsp_head_pipeline.h",cdir/"g3_rsp_head_pipeline.h")
        shutil.copyfile(LANE/"g3_fixed_attention.h",cdir/"g3_fixed_attention.h")
        mode={"softmax":1,"fused":2}[a.mode]
        main=(cdir/"main.c").read_text()
        main=once(main,'#include "g3_attention_pipeline.h"',
                  f'#define G3_RSP_HEAD_MODE {mode}\n#include "g3_rsp_head_pipeline.h"\n#define g3_attention_pipeline g3_rsp_head_pipeline')
        (cdir/"main.c").write_text(main)
        core=(cdir/"e2e_core.c").read_text()
        core=once(core,ANCHOR,REPLACE)
        core='#include "g3_fixed_attention.h"\n'+core
        (cdir/"e2e_core.c").write_text(core)
    post_src={x:sha(cdir/x) for x in baseline_src}
    manifest={"mode":a.mode,"baseline_files":baseline_src,"staged_files":post_src,
              "default_off_byte_identical_sources":baseline_src==post_src if a.mode=="off" else None,
              "rsp_size":None,"host_replay":None,
              "warning":"This build stages a host/unclean fixture, not a physical SD-valid ROM. Do NOT flash."}
    (out/"prototype.json").write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n")
    if not (a.build_rom or a.build_host):return
    m=json.loads(PINNED.read_text())
    build=out/"build"
    obj=build/"obj";obj.mkdir(parents=True)
    (obj/"fsroot").symlink_to(BASE/"build/obj/fsroot",target_is_directory=True)
    if a.build_rom:
        cmd=list(m["build_command"])
        cmd[2]=str(cdir/"Makefile")
        cmd=[('PROJECT_ROOT='+str(source) if s.startswith('PROJECT_ROOT=') else s) for s in cmd]
        env=dict(os.environ,N64_INST=str(TOOLCHAIN))
        call(cmd,cwd=build,env=env,stdout=(out/"build.log").open("w"),
             stderr=subprocess.STDOUT)
        elf=obj/"rsp_attention_kv.elf"
        sz=subprocess.check_output([str(TOOLCHAIN/"bin/mips64-elf-size"),str(elf)],text=True)
        print(sz,flush=True)
        entry=sz.strip().splitlines()[-1].split()
        manifest["rsp_size"]={"text_bytes":int(entry[0]),"data_bytes":int(entry[1])}
        assert all(v<=4096 for v in (int(entry[0]),int(entry[1]))), "RSP 4KiB budget violated"
    if a.build_host:
        from run_host_eval import FLAGS,PRIVATE
        exe=out/"host-replay"
        cmd=["cc",*FLAGS,"-I"+str(cdir),str(cdir/"host_engram_replay.c"),
             str(cdir/"e2e_core.c"),"-lm","-o",str(exe)]
        call(cmd,cwd=ROOT)
        assets=[BASE/"oracle/weights_full.bin",BASE/"oracle/prompts.bin",
                BASE/"engram_kv_fused.bin",BASE/"engram_norms.bin",
                PRIVATE/"exp-e1/sol11_bank.bin",BASE/"oracle/moe_experts.bin"]
        env=dict(os.environ,T64_G3_ASSETS=str(obj/"fsroot"))
        with (out/"host-t75.txt").open("w") as stdout,(out/"host.err").open("w") as stderr:
            call([str(exe),*(str(x) for x in assets)],cwd=ROOT,env=env,
                 stdout=stdout,stderr=stderr)
        rows=(out/"host-t75.txt").read_text().splitlines()
        expected=(PRIVATE/"expected-t75.txt").read_text().splitlines()
        assert len(rows)==len(expected)==128
        ids=sum(x.split()[0]==y.split()[0] for x,y in zip(rows,expected))
        exact=sum(x==y for x,y in zip(rows,expected))
        manifest["host_replay"]={"lines":len(rows),"base_t75_ids":ids,"base_t75_full":exact}
        assert ids==128, "fixed contract changed T75 ID stream"
        print("HOST:",manifest["host_replay"],flush=True)
    (out/"prototype.json").write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n")

if __name__=="__main__":
    main()
