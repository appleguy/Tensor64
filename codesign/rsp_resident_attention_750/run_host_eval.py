#!/usr/bin/env python3
"""Build two real SFT-A T75 host replays with shadow C numeric instrumentation.

Does not mutate source tree or call any console, SC64, model server or WRX80.
"""
from __future__ import annotations
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
LANE = Path(__file__).resolve().parent
STAGE = ROOT / "codesign/binding_chain_750/lever2/rom-off/g5l2"
CDIR = STAGE / "source/benchmarks/n64/e2e_decoder_v1"
SHADOW = LANE / "shadow/benchmarks/n64/e2e_decoder_v1"
PRIVATE = Path("/Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom")
FLAGS = [
    "-O2", "-std=c11", "-fno-fast-math", "-ffp-contract=off",
    "-DE_F_CFG=704", "-DE_LOOPS_CFG=4", "-DX5V6_G=5", "-DX5V6_R=2",
    "-DX5V6_MOE_E=10", "-DX5V6_MOE_EXPERT=640",
    "-DX5V6_MOE_ROUTER_GEMV=1", "-DX5V6_A2=1",
    "-DX5V6_VOCAB=16384", "-DX5V6_CTX=256",
]
ANCHOR = """            memset(s->wcodes + h * E_CTX + n, 0, (E_CTX - n) * sizeof(s->wcodes[0]));
        }
        if (be->sync_out) be->sync_out(be->ctx, s->wcodes, sizeof(s->wcodes));"""
REPLACEMENT = """            memset(s->wcodes + h * E_CTX + n, 0, (E_CTX - n) * sizeof(s->wcodes[0]));
            if (!g3_reference_eval(s->pos,h,n,s->kdots+h*E_CTX,
                    ks,vs,s->qscale[h],sc,s->wcodes+h*E_CTX,
                    ws,&s->wscale[h],s->wcodes+h*E_CTX)) return false;
        }
        if (be->sync_out) be->sync_out(be->ctx, s->wcodes, sizeof(s->wcodes));"""

def execute(args, *, stdout=None, stderr=None, env=None):
    subprocess.run(args, check=True, cwd=ROOT, stdout=stdout, stderr=stderr, env=env)

def main():
    SHADOW.mkdir(parents=True, exist_ok=True)
    kdir = SHADOW.parent / "kernels"
    if not kdir.exists(): kdir.symlink_to(STAGE / "source/benchmarks/n64/kernels")
    for f in CDIR.iterdir():
        if f.name == "e2e_core.c" or not f.is_file(): continue
        target = SHADOW / f.name
        if not target.exists(): target.symlink_to(f)
    core = (CDIR / "e2e_core.c").read_text()
    assert core.count(ANCHOR) == 1, "host-core attention anchor drift"
    modified = core.replace(ANCHOR, REPLACEMENT, 1)
    modified = '#include "g3_eval_hook.h"\n' + modified
    (SHADOW / "e2e_core.c").write_text(modified)
    env = dict(os.environ, T64_G3_ASSETS=str(STAGE / "build/obj/fsroot"))
    args = [
        str(STAGE / "oracle/weights_full.bin"),
        str(STAGE / "oracle/prompts.bin"),
        str(STAGE / "engram_kv_fused.bin"),
        str(STAGE / "engram_norms.bin"),
        str(PRIVATE / "exp-e1/sol11_bank.bin"),
        str(STAGE / "oracle/moe_experts.bin"),
    ]
    modes=[("audit","-DG3_REFERENCE_AUDIT=1"),
           ("fixed","-DG3_REPLAY_FIXED_SOFTMAX=1")]
    if "--fixed-only" in sys.argv: modes=modes[1:]
    for name, define in modes:
        exe = LANE / ("host-replay-" + name)
        compile_cmd = ["cc", *FLAGS, define, "-I" + str(SHADOW),
                       "-I" + str(LANE), str(CDIR / "host_engram_replay.c"),
                       str(SHADOW / "e2e_core.c"), "-lm", "-o", str(exe)]
        execute(compile_cmd)
        with (LANE / (name + "-t75.txt")).open("w") as o, (
                LANE / (name + "-metrics.txt")).open("w") as e:
            execute([str(exe), *args], stdout=o,stderr=e,env=env)
        rows = (LANE / (name + "-t75.txt")).read_text().splitlines()
        expected = (PRIVATE / "expected-t75.txt").read_text().splitlines()
        assert len(rows)==len(expected)==128,(name,len(rows),len(expected))
        match = sum(a==b for a,b in zip(rows,expected))
        ids = sum(a.split()[0]==b.split()[0] for a,b in zip(rows,expected))
        metrics = next((json.loads(line.partition("G3_HEAD_EVAL ")[2])
                        for line in (LANE / (name + "-metrics.txt")).read_text().splitlines()
                        if line.startswith("G3_HEAD_EVAL ")),None)
        print(json.dumps({"variant":name,"rows":len(rows),
               "reference_rows_exact":match,"reference_token_id_agreement":ids,
               "numeric":metrics},sort_keys=True),flush=True)

if __name__ == "__main__":
    main()
