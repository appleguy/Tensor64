#!/usr/bin/env python3
"""Sequenced native Windows CUDA depth-18 / Engram / MoE controls.

Wait for G10/G11 LONG_SERIES_COMPLETE before any GPU admission. No
Mac/MPS training, no overwrites, no extra trainer, no inference shutdown.
Pre-existing Windows frozen source/validation/tokenizer/persona pinned
through run_streamed_groups_windows_overnight.py. Short 48-step QAT canary
before each exploratory 20k study. Compare only within matched pairs.
"""
from __future__ import annotations
import json
import pathlib
import subprocess
import sys
import time

import run_streamed_groups_windows_overnight as B

OUT=B.R/"runs"/"cuda_depth18_engram_moe_20261012_v5"
PREV=B.R/"runs"/"overnight_streamed_group_sections_20261012_v4"/"events.jsonl"

SHARED=dict(B.BASE,kv_share_loops=True)
DENSE_12=dict(SHARED,n_groups=3,n_physical_layers=2,loops=2,shared_ffn_hidden=1792)
DENSE_18=dict(DENSE_12,loops=3)
ENGRAM_CTRL=dict(SHARED,n_groups=2,n_physical_layers=2,loops=3,shared_ffn_hidden=1792)
RESIDENT_A2=dict(SHARED,n_groups=1,n_physical_layers=4,loops=3,
                 shared_ffn_hidden=1408,core_resident=True)
RESIDENT_M3=dict(RESIDENT_A2,use_moe=True,top_k=2,
                 route_mode="per_layer",capacity_factor=1.5)

ARMS=(
 # Get retrieval effectiveness on CUDA first, but no Engram promotion from short pilots.
 ("E0_12step_none",ENGRAM_CTRL,"engram"),
 ("EH_12step_hashed_16k",dict(ENGRAM_CTRL,use_engram=True,
                            engram_slots=16381,engram_dim=64),"engram"),
 # Matched 12 versus 18 effective-depth with exactly six unique physical layers.
 ("D12_3x2x2",DENSE_12,"depth"),
 ("D18_3x2x3",DENSE_18,"depth"),
 ("D18_3x2x3_reinject",dict(DENSE_18,loop_inject=True),"depth"),
 # Rerun the old Mac MoE claim on the SAME Windows CUDA frozen input bytes.
 ("A2_12step_dense",RESIDENT_A2,"moe"),
 ("M3_12step_route_tied_moe",RESIDENT_M3,"moe")
)
ARM_MAP={name:cfg for name,cfg,_ in ARMS}

def validate():
    assert len(ARM_MAP)==len(ARMS)
    for name,cfg,_ in ARMS:
        assert cfg["kv_share_loops"] is True
        assert cfg["n_groups"]*cfg["n_physical_layers"]*cfg["loops"] in (12,18)
        assert cfg["use_moe"] is False or cfg["route_mode"]=="per_layer"
    for a,b in ((DENSE_12,DENSE_18),(DENSE_18,ARM_MAP["D18_3x2x3_reinject"])):
        assert a["n_groups"]==b["n_groups"] and a["n_physical_layers"]==b["n_physical_layers"]
        assert a["shared_ffn_hidden"]==b["shared_ffn_hidden"]
    assert DENSE_18["n_groups"]*DENSE_18["n_physical_layers"]*DENSE_18["loops"]==18
    assert DENSE_12["n_groups"]*DENSE_12["n_physical_layers"]*DENSE_12["loops"]==12

def wait_for_g10_g11():
    deadline=time.monotonic()+24*3600
    while True:
        if not PREV.is_file() or PREV.is_symlink():
            raise RuntimeError("G10/G11 journal absent or redirected")
        rows=PREV.read_text().splitlines()
        event=json.loads(rows[-1]).get("event") if rows else None
        if event=="LONG_SERIES_COMPLETE":
            # Prior 2 arms must have independently written complete receipts.
            for name in ("G10_3groups2layers2passes_f1792",
                         "G11_2groups3layers2passes_f1792"):
                d=PREV.parent/("study80k_"+name)
                r=json.loads((d/"receipt.json").read_text())
                if (r.get("state")!="COMPLETE" or r.get("steps")!=80000 or
                    r.get("total_tokens")!=655360000 or
                    B.sha(d/"final.pt")!=r.get("final_sha256") or
                    B.sha(d/"latest.pt")!=r.get("latest_sha256")):
                    raise RuntimeError("preceding CUDA checksum gate failed: "+name)
            return
        if event=="LONG_SERIES_HALTED":
            raise RuntimeError("G10/G11 did not complete safely")
        if time.monotonic()>deadline:
            raise RuntimeError("24h wait for G10/G11 exceeded, no GPU use")
        time.sleep(30)

def main():
    validate()
    if sys.platform!="win32":raise RuntimeError("WRX80 Windows CUDA only")
    if OUT.exists() or OUT.is_symlink():
        raise RuntimeError("create-only output root occupied")
    if subprocess.check_output(["git","-C",str(B.REPO),"branch","--show-current"],text=True).strip()!="main":
        raise RuntimeError("main-only gate failed")
    OUT.mkdir(parents=True,exist_ok=False)
    j=OUT/"events.jsonl"
    B.OUT=OUT
    with j.open("x",buffering=1) as log:
        def event(name,**kw):
            log.write(json.dumps({"epoch":time.time(),"event":name,**kw})+"\n")
        event("QUEUED_WAIT_G10_G11",order=[a[0] for a in ARMS],
              phases=["canary_48step","study_20000step"],training_host="WRX80 CUDA")
        try:
            wait_for_g10_g11()
            B.preflight()
            pins=B.sources()
            event("G10_G11_SHA_VERIFIED",pins=pins)
            for name,cfg,cohort in ARMS:
                for phase in ("canary","study"):
                    event("START",arm=name,cohort=cohort,phase=phase)
                    state=B.stage(name,cfg,phase,pins)
                    event("ARM_VERIFIED",arm=name,cohort=cohort,phase=phase,state=state)
            event("SERIES_COMPLETE")
        except BaseException as e:
            event("SERIES_HALTED",reason=repr(e))
            raise

if __name__=="__main__":
    main()
