#!/usr/bin/env python3
"""Two-point descriptive geometry projection from VERIFIED physical captures.

This is deliberately NOT a calibrated RSP/RDP model or a confidence bound.
It interpolates/extrapolates the two full-neural-scene timing observations,
only to order new physical candidates, subject to the 2D framebuffer floor.
"""
from pathlib import Path
import argparse
import json

def project(folder: Path, triangle_counts=(192,144)):
    records={}
    for variant in ("full","lowmesh","2d_only"):
        p=folder/f"{variant}.verified.json"
        if not p.exists():
            raise ValueError(f"Missing physically verified {variant} capture")
        d=json.loads(p.read_text())
        if d.get("evidence")!="MEASURED-PHYS: CPU CP0 intervals + HOST-USB FPS" or d.get("sample_blocks",0)<2:
            raise ValueError(f"Nonphysical or insufficient record: {variant}")
        records[variant]=d
    full=records["full"]
    low=records["lowmesh"]
    if full["triangles_per_frame"]!=576 or low["triangles_per_frame"]!=256:
        raise ValueError("Different mesh counts invalidate two-point comparison")
    ft=full["interval_us"]["frame_us"]
    lt=low["interval_us"]["frame_us"]
    cpu_record=(full["interval_us"]["rdpq_record_us"]-low["interval_us"]["rdpq_record_us"])/320
    frame_slope=(ft-lt)/320
    floor=records["2d_only"]["interval_us"]["frame_us"]
    predictions=[]
    for tris in triangle_counts:
        if tris<=0 or tris>=256:
            raise ValueError("Projection restricted to lowmesh extrapolations 1..255")
        unbounded=lt+(tris-256)*frame_slope
        bounded=max(unbounded,floor)
        predictions.append({"triangles":tris,"linear_frame_interval_us":round(unbounded,2),
                            "frame_interval_with_measured_2d_floor_us":round(bounded,2),
                            "projected_fps":round(1e6/bounded,2)})
    return {"schema":"neural_dream_two_point_mesh_projection_v1",
            "evidence":"PHYSICAL-DERIVED-HYPOTHESIS-NOT-MEASURED-PHYS",
            "reference_variants":{"full":full["rom_sha256"],"lowmesh":low["rom_sha256"],
                                  "2d_only":records["2d_only"]["rom_sha256"]},
            "observed_full_fps":full["timestamp_frame_fps"],
            "observed_lowmesh_fps":low["timestamp_frame_fps"],
            "rdpq_record_slope_us_per_triangle":round(cpu_record,3),
            "frame_interval_slope_us_per_triangle":round(frame_slope,3),
            "predictions":predictions,
            "limits":"Two unreplicated sessions, screen blanking/VI floor and RDP backpressure nonlinear. No error bars; predictions rank candidate ROMs, not promise results."}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("verified_physical_capture_folder",type=Path)
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    result=project(args.verified_physical_capture_folder)
    serialized=json.dumps(result,indent=2)+"\n"
    print(serialized,end="")
    if args.output: args.output.write_text(serialized)

if __name__=="__main__":main()
