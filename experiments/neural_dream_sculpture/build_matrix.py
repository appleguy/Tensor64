#!/usr/bin/env python3
"""Build a strictly isolated N64 visualizer comparison matrix; no console I/O.

Each ROM is compiled into a different build directory; NEVER reuse objects
between different -D flags. No inference service, expensive external tools,
or destructive cache cleaning. The JSON manifest is in ignored build-matrix/.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent
N64_INST=Path.home()/".local/share/n64-toolchain"
COMMON=dict(DREAM_ART=1,DREAM_FIXED=1,DREAM_BG_TEX=1,DREAM_BG_FAST=0,DREAM_FAMILY=0,
            DREAM_SCENE=0,DREAM_NCA_ENABLE=1,DREAM_NCA_PERIOD=3,DREAM_ANCHOR_Q8=0,
            DREAM_TEX_PERIOD=3,DREAM_PALETTE_CYCLE=1,
            DREAM_PALETTE_STYLE=0,DREAM_MESH_U=24,DREAM_MESH_V=12,
            DREAM_CI4=0,DREAM_UPSCALE=0,DREAM_SYNC_FENCE=0,
            DREAM_STAGED_FENCE=0,DREAM_CAPTURE_PIXELS=0)
VARIANTS=[
    ("full",{}),
    ("2d_only",dict(DREAM_SCENE=1)),
    ("3d_only",dict(DREAM_SCENE=2)),
    ("nca_frozen",dict(DREAM_NCA_ENABLE=0)),
    ("palette_static",dict(DREAM_PALETTE_CYCLE=0)),
    ("fenced",dict(DREAM_SYNC_FENCE=1)),
    ("staged_fence",dict(DREAM_SYNC_FENCE=1,DREAM_STAGED_FENCE=1)),
    ("coral64",dict(DREAM_FAMILY=1,DREAM_CI4=1,DREAM_UPSCALE=1)),
    ("caustic_full",dict(DREAM_FAMILY=2)),
    ("ultraviolet",dict(DREAM_PALETTE_STYLE=1)),
    ("bioluminescent",dict(DREAM_PALETTE_STYLE=2)),
    ("lowmesh",dict(DREAM_MESH_U=16,DREAM_MESH_V=8)),
    ("nca_period6",dict(DREAM_NCA_PERIOD=6)),
    ("tex_period6",dict(DREAM_TEX_PERIOD=6)),
    ("both_period6",dict(DREAM_NCA_PERIOD=6,DREAM_TEX_PERIOD=6)),
    ("bg_fast",dict(DREAM_BG_FAST=1)),
    ("bg_fast_2d",dict(DREAM_BG_FAST=1,DREAM_SCENE=1)),
    ("anchor_2d",dict(DREAM_SCENE=1,DREAM_ANCHOR_Q8=19)),
    ("anchor_lowmesh",dict(DREAM_MESH_U=16,DREAM_MESH_V=8,DREAM_ANCHOR_Q8=19)),
    ("mesh192",dict(DREAM_MESH_U=12,DREAM_MESH_V=8)),
    ("mesh144",dict(DREAM_MESH_U=12,DREAM_MESH_V=6)),
    ("mesh144_period6",dict(DREAM_MESH_U=12,DREAM_MESH_V=6,DREAM_NCA_PERIOD=6,DREAM_TEX_PERIOD=6)),
    ("coral_longtrain",dict(DREAM_FAMILY=3,DREAM_SCENE=1)),
]
def plan():
    rows=[]
    for name,updates in VARIANTS:
        flags=dict(COMMON,**updates)
        assert not flags["DREAM_UPSCALE"] or flags["DREAM_CI4"]
        assert not flags["DREAM_STAGED_FENCE"] or flags["DREAM_SYNC_FENCE"]
        rows.append(dict(name=name,rom=f"dream_v2_{name}.z64",
                         build_dir=f"build-v2-{name}",flags=flags))
    assert len({r["rom"] for r in rows})==len(rows)
    return rows

def build():
    if not (N64_INST/"include"/"n64.mk").exists():
        raise RuntimeError("Native N64 libdragon SDK not installed at expected prefix")
    env={**os.environ,"N64_INST":str(N64_INST),
         "PATH":str(N64_INST/"bin")+os.pathsep+os.environ.get("PATH","")}
    rows=plan()
    for row in rows:
        cmd=["make",f"ROM_NAME={row['rom'][:-4]}",f"BUILD_DIR={row['build_dir']}"]
        cmd +=[f"{k}={v}" for k,v in sorted(row["flags"].items())]
        cmd += ["-j2"]
        subprocess.run(cmd,cwd=HERE,env=env,check=True,stdout=subprocess.DEVNULL)
        p=HERE/row["rom"]
        row["sha256"]=hashlib.sha256(p.read_bytes()).hexdigest()
        row["bytes"]=p.stat().st_size
        print(f"{row['name']}: {row['sha256'][:16]} {row['bytes']} bytes",flush=True)
    out=HERE/"build-matrix"
    out.mkdir(exist_ok=True)
    (out/"manifest.json").write_text(json.dumps({"schema":"neural_dream_v2_matrix",
         "evidence":"HOST-COMPILATION-NOT-PHYSICAL","variants":rows},indent=2)+"\n")
    print("Wrote",out/"manifest.json")
    return rows

if __name__=="__main__":
    import argparse
    a=argparse.ArgumentParser()
    a.add_argument("--run",action="store_true",
                   help="Build native ROMs instead of printing the matrix")
    args=a.parse_args()
    if args.run: build()
    else: print(json.dumps(plan(),indent=2))
