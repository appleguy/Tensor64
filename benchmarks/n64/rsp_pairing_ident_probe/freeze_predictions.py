#!/usr/bin/env python3
"""ANALYTIC/SIM: immutable projections from the CURRENT Tick RSP model.

This command never reads a capture, launches a ROM, or modifies model code.
"""
import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
sys.path.insert(0,str(REPO))
from codesign.pipeline.rsp import RSPInstruction, simulate_rsp, hazard_check
from codesign.pipeline.parameters import RSPParameters, manifest as parameters_manifest
from codesign.event_sim.rsp_pipe import Instruction, parse_listing
from gen_cases import build_manifest, digest
from isa import decode

MODEL_FILES=("codesign/pipeline/rsp.py","codesign/pipeline/parameters.py",
             "codesign/event_sim/rsp_pipe.py")


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def instruction(word):
    d=decode(word)
    if d.op in {"vmov","vnop","vrcp","vrcpl","vrcph"}:
        # Explicit whole-register adapter, not a new timing model. Tick has
        # no textual decoder for these or raw fake fields/divider state.
        reads=set() if d.op=="vnop" else {f"$V{d.rt:02d}"}
        writes=set() if d.op=="vnop" else {f"$V{d.rd:02d}","ACC"}
        return Instruction(d.op,(),"VU",frozenset(reads),frozenset(writes),original=d.assembly())
    item=parse_listing(d.assembly())[0]
    if d.op=="ltv":
        item=replace(item,writes=frozenset(f"$V{v:02d}" for v in range(d.rt & ~7,(d.rt & ~7)+8)))
    return item


def timing_trace(trace):
    return tuple(RSPInstruction(instruction(s.word),s.pc,s.address,s.width,s.taken,s.target_entry) for s in trace)


def freeze():
    cases,images,outputs,traces=build_manifest()
    projections=[]
    for c in cases["cases"]:
        row=dict(id=c["id"],name=c["name"],family=c["family"],rules=c["rules"],profiles={})
        for profile in ("conservative_v1","ares_registers_v1"):
            roles={}
            for role in ("case","null"):
                trace=timing_trace(traces[c["roles"][role]["symbol"]])
                try:
                    r=simulate_rsp(trace,pairing=profile)
                    p=c["body_pc"]
                    sample=[i for i,e in enumerate(trace) if p <= e.pc < p+4*c["body_static_words"]][:12]
                    roles[role]=dict(cycles=r.cycles,dual_issues=r.dual_issues,stalls=r.stalls,
                                     first_body_issue_cycles=[r.issue_cycles[i] for i in sample],
                                     uncertain_hazards=len(r.hazards))
                except ValueError as e:
                    roles[role]=dict(unmodelled=str(e))
            row["profiles"][profile]=roles
            if all("cycles" in r for r in roles.values()):
                delta=roles["case"]["cycles"]-roles["null"]["cycles"]
                row["profiles"][profile]["case_minus_null_rsp_issue_clocks"]=delta
                row["profiles"][profile]["nominal_count_delta"]={"numerator":3*delta,"denominator":4}
        if c["family"] in {"raw_fake","single_lane","divider_state"}:
            row["projection_limit"]="Whole-register adapter only; Tick does not represent raw fake fields, per-lane/divider readiness. Numeric projection is not the R15 opcode predicate."
        projections.append(row)
    source_head=subprocess.check_output(["git","-C",str(REPO),"rev-parse","HEAD"],text=True).strip()
    return dict(schema="t64_rsp_pairing_predictions_v1",evidence="ANALYTIC / SIM / UNCLEAN",
                model_source_head_at_freeze=source_head,
                model_files_sha256={f:sha(REPO/f) for f in MODEL_FILES},
                adapter_sha256=sha(Path(__file__)),
                generator_sha256={f:sha(HERE/f) for f in ("gen_cases.py","isa.py","oracle.py")},
                case_list_sha256=digest(cases),parameters=parameters_manifest(RSPParameters()),
                projections=projections,
                residuals=["CPU launch/poll/halt costs and Count quantization absent; no end-to-end latency claim",
                           "Point parameters uncalibrated; nominal Count conversion is 3/4, not an external clock calibration",
                           "No PHYS/EMU run, no independent review, no speed/fit/model-quality/clean-data claim",
                           "Tick missing raw false fields, partial-lane masks, reciprocal state/timing; LTV refused in ares profile",
                           "No DMA, RDRAM/PI arbitration, memory timing changes, or model/data/training experiment",
                           "Functional oracle is sequential and narrow, not an independent silicon or pipeline oracle; FNV32 collision risk"],
                falsification_policy="preregistration.md; thresholds apply to paired raw Count medians, never adjusted or fitted against this capture")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,default=HERE/"predictions.frozen.json")
    args=p.parse_args()
    data=freeze()
    with args.output.open("x") as f: f.write(json.dumps(data,indent=2,sort_keys=True)+"\n")
    print("ANALYTIC: froze",len(data["projections"]),"projections; SHA256",sha(args.output))
