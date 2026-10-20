#!/usr/bin/env python3
"""Summarize VERIFIED physical N64 Neural Dream v2 capture batches only.

No console access and no inventing missing variants. Relative improvements
are descriptive for independent short sessions, not statistical proof.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

CONTRASTS=(
 ("2d_only","full","2D without 3D geometry"),
 ("3d_only","full","3D without 2D background"),
 ("lowmesh","full","256 versus 576 triangles"),
 ("nca_frozen","full","Disable recurrent NCA updates"),
 ("nca_period6","full","Neural update every 6 frames"),
 ("tex_period6","full","Texture upload every 6 frames"),
 ("both_period6","full","Both updates every 6 frames"),
 ("bg_fast","full","Fast background trig"),
 ("bg_fast_2d","2d_only","Fast background trig, 2D-only"),
 ("fenced","full","Blocking RDP fence; async overlap disabled"),
 ("staged_fence","fenced","RSP syncpoint plus RDP fence"),
 ("coral64","full","Different trained family + CI4 upscaling: confounded"),
 ("caustic_full","full","Different trained family, same geometry"),
 ("ultraviolet","full","Curated color palette"),
 ("bioluminescent","full","Curated color palette"),
 ("anchor_2d","2d_only","Learned-state anchor enabled, same 2D scene"),
 ("coral_longtrain","2d_only","New learned coral weights, same 2D geometry; family also changes"),
 ("mesh192","lowmesh","192 versus 256 triangle tessellation"),
 ("mesh144","lowmesh","144 versus 256 triangle tessellation"),
 ("mesh144_period6","mesh144","NCA and tex cadence 6 at 144 triangles; changes two axes"),
)

def analyze(folder:Path):
    summary=json.loads((folder/"summary.json").read_text())
    recorded={r["name"] for r in summary.get("completed",[])}
    completed={}
    for name in sorted(recorded):
        path=folder/f"{name}.verified.json"
        if not path.exists():raise ValueError(f"unverified completed record {name}")
        data=json.loads(path.read_text())
        if data.get("evidence")!="MEASURED-PHYS: CPU CP0 intervals + HOST-USB FPS":
            raise ValueError(f"nonphysical record {name}")
        if data.get("sample_blocks",0)<2:
            raise ValueError(f"insufficient physical samples for {name}")
        listed=next(x for x in summary["completed"] if x["name"]==name)
        if listed["rom_sha256"]!=data["rom_sha256"]:
            raise ValueError(f"ROM hash disagrees with private summary for {name}")
        if listed["fps"]!=data["timestamp_frame_fps"]:
            raise ValueError(f"FPS disagrees with private summary for {name}")
        completed[name]=data
    contrasts=[]
    for variant,base,description in CONTRASTS:
        if variant not in completed or base not in completed:continue
        a=completed[variant]
        b=completed[base]
        delta=100*(a["timestamp_frame_fps"]/b["timestamp_frame_fps"]-1)
        ia=a["interval_us"]
        ib=b["interval_us"]
        phase_deltas={}
        for key in ("model_us","cpu_mesh_us","fb_wait_us","rdpq_record_us",
                    "rsp_tail_us","detach_us","frame_us"):
            if key in ia and key in ib:
                phase_deltas[key]=round(ia[key]-ib[key],2)
        contrasts.append(dict(variant=variant,baseline=base,
            interpretation=description,
            variant_fps=a["timestamp_frame_fps"],baseline_fps=b["timestamp_frame_fps"],
            fps_change_pct=round(delta,2),
            delta_cpu_phase_us=phase_deltas,
            physical_sessions_per_mode=1,
            warning="Unreplicated short sessions, not confidence interval or engine utilization"))
    # A requested ROM with a launcher log but no validated capture is a
    # *failed/blocked attempt*. Requested ROMs without launcher logs were
    # never attempted and must never appear as completed physical data.
    requested=summary.get("requested_names",[])
    blocked=[n for n in requested if n not in completed and
             (folder/f"{n}.launcher.log").exists()]
    unattempted=[n for n in requested if n not in completed and n not in blocked]
    return dict(schema="neural_dream_matrix_analysis_v1",
                measured_physical=True,full_matrix_complete=bool(summary.get("complete")),
                requested_variants=requested,blocked_variants=blocked,
                unattempted_variants=unattempted,
                batch_failure_reason=summary.get("failure_reason"),
                available_variants=sorted(completed),comparisons=contrasts,
                quality="No external video or blinded aesthetic verdict included",
                performance_caution="USB debug frame pacing, CPU CP0 phase intervals; no isolated RSP/RDP utilization or VI scanout data")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("verified_batch_folder",type=Path)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    result=analyze(a.verified_batch_folder)
    payload=json.dumps(result,indent=2)+"\n"
    print(payload,end="")
    if a.output:
        a.output.write_text(payload)
if __name__=="__main__":main()
