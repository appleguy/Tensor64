"""Freeze opt-in overlap counterfactual BEFORE any overlap console trace.

Only trusted B control calibration, frozen v2 PI ratio, ROM build manifest and
pre-overlap W7 physical note for the uncertainty envelope. No overlap capture.
"""
from __future__ import annotations
from pathlib import Path
from statistics import median
import hashlib,json
from .predict import VerifiedInputs
from .resim import TokenSim
from .overlap_model import attach_model
from .freeze_pifast import scaled
from .freeze_shape import BROOT,BSESSIONS,ms

HERE=Path(__file__).resolve().parent
OUTPUT=HERE/"frozen/heldout_overlap_g5l2_fast_v1_prediction.json"
MAN=Path("/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_overlap/builds_ovl_v1/g5l2/manifest.json")
CASES={"p5_steady":"none","p5_sd8_hold_steady":"hold","p5_sd8_sched_steady":"sched"}
W7="/Volumes/NVM/AI_Coding_Projects/Tensor64/docs/research_notes/2026-10-20_w7_overlap_results_v1.md"
SOURCES=("x5v6_overlap.h","x5v6_trace.h","x5v6_main.c")
ROM_SHA="c58671da1725756f894db7adbb6bb3df556a60a239c7107fee917ed4896d2822"

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def busy(p,kind):
    a,b=p.token_starts[1],p.token_starts[3]
    return ms(sum(max(0,min(stop,b)-max(start,a)) for k,start,stop,_ in p.operation_spans if k==kind)/2)

def shared(p):
    # CPU spans do not overlap each other; RSP spans are FIFO ordered.
    a,b=p.token_starts[1],p.token_starts[3]
    cpu=[(max(st,a),min(en,b)) for k,st,en,_ in p.operation_spans if k=="cpu" and st<b and en>a]
    rsp=[(max(st,a),min(en,b)) for k,st,en,_ in p.operation_spans if k=="rsp" and st<b and en>a]
    together=0
    i=j=0
    while i<len(cpu) and j<len(rsp):
        together+=max(0,min(cpu[i][1],rsp[j][1])-max(cpu[i][0],rsp[j][0]))
        if cpu[i][1]<rsp[j][1]:i+=1
        else:j+=1
    return ms(together/2)

def sample(cal,mode,rate,setup=1.):
    c,specs=attach_model(cal,rate,setup)
    m=TokenSim(c,mode,stage_check=False,overlap_specs=specs)
    p=m.run()
    overlap=shared(p)
    return {
      "wall_ms_per_token":p.ms(),
      "CPU_busy_ms_per_token":busy(p,"cpu"),
      "RSP_busy_ms_per_token":busy(p,"rsp"),
      "PI_busy_ms_per_token":busy(p,"pi"),
      "SD_busy_ms_per_token":busy(p,"sd"),
      "PI_idle_ms_per_token":p.ms()-busy(p,"pi"),
      "exposed_RSP_wait_ms_per_token":busy(p,"rsp_wait"),
      "exposed_CPU_nonoverlapped_with_RSP_ms_per_token":busy(p,"cpu")-overlap,
      "CPU_RSP_concurrent_ms_per_token":overlap,
      "PI_fence_block_ms_per_token":busy(p,"pi_fence"),
      "RSP_command_count":p.counters["rsp_submits"],
      "OVL_attention_stages":80,"OVL_FFN_stages":80,
      "per_pass_means":{k:busy(p,span)/20 for k,span in
             (("CPU_busy_ms","cpu"),("RSP_busy_ms","rsp"),("PI_busy_ms","pi"),
              ("exposed_RSP_wait_ms","rsp_wait"))},
      "steady_token_periods_ms":[ms(p.token_starts[i+1]-p.token_starts[i]) for i in (1,2)],
    }

def freeze():
    if OUTPUT.exists():raise RuntimeError("refusing overlap freeze overwrite")
    j=json.loads(MAN.read_text())
    if j["rom_sha256"]!=ROM_SHA:raise RuntimeError("overlap ROM manifest SHA")
    if (j["groups"],j["loops_per_group"],j["ffn"],j["engram"])!=(5,2,1344,"real"):
        raise RuntimeError("overlap geometry mismatch")
    flags=" ".join(j["build_command"]+j["build_flags"])
    for flag in ("X5V6_OVERLAP=1","X5V6_PI_FAST=1","X5V6_TEXT_PAD=8192","X5V6_MOE_E=0"):
        if flag not in flags:raise RuntimeError("missing ROM flag "+flag)
    src=MAN.parent/"source/benchmarks/n64/e2e_decoder_v1"
    first=src/"x5v6_overlap.h"
    words=first.read_text()
    for required in ("X5O_CHUNKS = E_F / X5O_CHUNK_ROWS","for (unsigned c = 0; c < X5O_CHUNKS; ++c)",
                     "x5o_key_issue","x5o_val_issue","w7_attn_pipeline"):
        if required not in words:raise RuntimeError("source rule missing "+required)
    ins=VerifiedInputs()
    rate=ins.v2["PI_ratio_source"]["empirical_fast_to_ctrl"]
    control={}
    pred={}
    sensitivities={}
    score=json.loads((HERE/"results/heldout_pifast_v2_g5l2_score.json").read_text())
    physical={case:score["cases"][case]["B_wall_ms"] for case in CASES}
    for case,mode in CASES.items():
        cal=ins.get("p5_steady" if mode=="none" else "p5_sd8_hold_steady")
        ctl=TokenSim(scaled(cal,rate),"none" if mode=="none" else mode,stage_check=False).run()
        control[case]=ctl.ms()
        pred[case]=sample(cal,mode,rate)
        pred[case]["delta_vs_SIM_fast_v3_ms"]=pred[case]["wall_ms_per_token"]-ctl.ms()
        pred[case]["delta_vs_MEASURED_PHYS_fast_v3_ms"]=pred[case]["wall_ms_per_token"]-physical[case]
        vals=[]
        # B permitted sessions, per-case no overlap captures ever used;
        # plus ares 3.502% per-command GEMV factor as envelope.
        for i in range(len(BSESSIONS)):
            cc=__import__("codesign.event_sim.calibration",fromlist=["calibrate"]).calibrate(
                    "p5_steady" if mode=="none" else "p5_sd8_hold_steady",
                    i,capture_root=BROOT,sessions=BSESSIONS)
            for mult in (1.0,1.03502):
                vals.append({"session":BSESSIONS[i],"rsp_setup_factor":mult,
                             "wall_ms":sample(cc,mode,rate,mult)["wall_ms_per_token"]})
        low=min(x["wall_ms"] for x in vals)
        high=max(x["wall_ms"] for x in vals)
        # Conservative model-transfer guard: W7 physical gain of
        # 38.6ms over 12 passes vs this ROM's 20-pass extrapolation,
        # plus max 8.2% CPU-memory contention and 2.3% PI effect from
        # W7 physical triple-engine matrix and 1% code-layout guard.
        w7gap=abs((ctl.ms()-pred[case]["wall_ms_per_token"])-38.6*20/12)
        guard=w7gap+0.082*pred[case]["CPU_busy_ms_per_token"]+0.023*pred[case]["PI_busy_ms_per_token"]+0.01*pred[case]["wall_ms_per_token"]
        pred[case]["band_ms_per_token"]=[low-guard,high+guard]
        pred[case]["delta_vs_MEASURED_PHYS_fast_v3_band_ms"]=[
            low-guard-physical[case],high+guard-physical[case]]
        pred[case]["uncertainty_components_ms"]={"legacy_W7_shape_gain_transfer":w7gap,
              "max_triple_engine_CPU_contention":0.082*pred[case]["CPU_busy_ms_per_token"],
              "PI_contention":0.023*pred[case]["PI_busy_ms_per_token"],
              "text_layout":0.01*pred[case]["wall_ms_per_token"]}
        sensitivities[case]=vals
    data={"kind":"Tensor64 pre-console X5V6_OVERLAP SIM freeze v1",
      "prediction_evidence":"SIM, UNVALIDATED overlap ROM; no overlap capture opened",
      "model":"source-driven W7 P1 per-head key/softmax/value dependencies and P2 14-command FIFO gate/up with CPU chunk finish; 80 passes; no physical overlap-wall constants",
      "ROM":{"rom_sha256":j["rom_sha256"],"manifest_sha256":sha(MAN),
             "source_snapshot_sha256":{p:sha(src/p) for p in SOURCES},
             "w7_pipe_h_sha256":sha(src/"w7_pipe.h"),
             "build_flags":j["build_command"],"build_rom_bytes":j["rom_bytes"]},
      "pre_overlap_inputs":{"frozen_pifast_v2_sha256":sha(HERE/"frozen/heldout_pifast_v2_g5l2_prediction.json"),
        "source_control_score_sha256":sha(HERE/"results/heldout_pifast_v2_g5l2_score.json"),
        "legacy_w7_note_path":W7,
        "legacy_w7_note_sha256":sha(W7),"B_calibration_hashes":ins.shape["allowed_calibration"]["trace_sha256"]},
      "PI_ratio":rate,"baseline_SIM":control,"baseline_MEASURED_PHYS_fast_v3":physical,
      "forecast":pred,"sensitivity_inputs":sensitivities,
      "assumptions_and_limits":[
        "No physical X5V6_OVERLAP trace existed or was opened before freeze; all RSP/CPU durations are prior non-overlap command classes",
        "RSP command work split by rows/cols (8 attention heads, 7x192 FFN chunks); extra fixed per-command setup not measured on x5, sensitivity 1.0..1.03502",
        "CPU stage work S_EPI + S_ACT split evenly over seven FFN chunks; whole attention CPU budget split evenly by eight heads",
        "W7 legacy P1+P2 gain 38.6ms for 12 passes is external scale sanity check, not a fitted wall-time offset",
        "CPU/RSP/PI RDRAM contention and cache behavior on x5v6 with fast PI unknown; envelope uses worst W7 triple-engine reductions and 1% layout",
        "Assumes opt-in text-pad8192 clears I-cache alias, and weight PI/SD source schedule unchanged; no kernel output validation yet",
        "Intervals are descriptive parameter sensitivity envelopes, NOT coverage-calibrated confidence intervals"
      ]}
    OUTPUT.write_text(json.dumps(data,sort_keys=True,indent=2)+"\n")
    with (OUTPUT.parent/"SHA256SUMS").open("a") as f:
        f.write(f"{sha(OUTPUT)}  {OUTPUT.name}\n")
    print(json.dumps({"sha256":sha(OUTPUT),"point":{c:{"wall_ms":x["wall_ms_per_token"],
                  "band":x["band_ms_per_token"],"delta_physical":x["delta_vs_MEASURED_PHYS_fast_v3_ms"],
                  "CPU":x["CPU_busy_ms_per_token"],"RSP":x["RSP_busy_ms_per_token"],
                  "PI":x["PI_busy_ms_per_token"],"wait":x["exposed_RSP_wait_ms_per_token"]}
              for c,x in pred.items()}},indent=2))
if __name__=="__main__":freeze()
