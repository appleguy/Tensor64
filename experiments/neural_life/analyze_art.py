#!/usr/bin/env python3
"""Objective proxy metrics for short HOST clips. They do not score beauty."""
import json
from pathlib import Path
import subprocess
import numpy as np
ROOT=Path(__file__).resolve().parent
OUT=ROOT/"artifacts"
result={}
for path in sorted(OUT.glob("*.mp4")):
    cmd=["ffmpeg","-v","error","-i",str(path),"-vf","fps=2,scale=128:128",
         "-f","rawvideo","-pix_fmt","rgb24","-"]
    raw=subprocess.check_output(cmd)
    frames=np.frombuffer(raw,np.uint8)
    frames=frames.reshape(-1,128,128,3).astype(np.float32)/255
    delta=float(np.mean(np.abs(np.diff(frames,axis=0))))
    edge=float((np.mean(np.abs(np.diff(frames,axis=1)))+
                np.mean(np.abs(np.diff(frames,axis=2))))*.5)
    bins=np.clip((frames*4).astype(np.int32),0,3)
    codes=bins[:,:,:,0]*16+bins[:,:,:,1]*4+bins[:,:,:,2]
    occupancy=int(len(np.unique(codes)))
    result[path.name]={"sampled_frames":len(frames),"temporal_rgb_l1":delta,
                       "spatial_gradient_l1":edge,"occupied_rgb_bins_out_of_64":occupancy,
                       "evidence":"HOST_VIDEO_PROXY"}
(OUT/"visual_metrics.json").write_text(json.dumps(result,indent=2)+"\n")
for k,v in result.items():
    print(f"{k:<30} time={v['temporal_rgb_l1']:.4f} edge={v['spatial_gradient_l1']:.4f} colors={v['occupied_rgb_bins_out_of_64']}")
