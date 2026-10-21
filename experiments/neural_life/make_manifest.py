#!/usr/bin/env python3
"""Hashes raw local host clips/images and committed source for traceability."""
import hashlib
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
entries=[]
for p in sorted((ROOT/"artifacts").glob("*")):
    if p.is_file() and p.name!="manifest.json":
        entries.append({"path":str(p.relative_to(ROOT)),
                        "sha256":hashlib.sha256(p.read_bytes()).hexdigest(),
                        "bytes":p.stat().st_size,"evidence":"HOST_SIMULATION"})
for name in ("life.py","main.c","weights.h","weights.npz","test_life.py",
             "baselines.py","fusion.py","test_visuals.py","training_metrics.json"):
    p=ROOT/name
    entries.append({"path":name,
                    "sha256":hashlib.sha256(p.read_bytes()).hexdigest(),
                    "bytes":p.stat().st_size,"evidence":"SOURCE_OR_CPU_MODEL"})
out={"program":"Tensor64 Neural Life alpha","timestamp_scope":"2026-10-21",
     "all_visuals":"host NumPy + procedural optics/ffmpeg, NOT emulator/real N64",
     "native_rom":"compiled only; no console testing performed",
     "entries":entries}
(ROOT/"artifacts/manifest.json").write_text(json.dumps(out,indent=2)+"\n")
print(f"manifest: {len(entries)} entries, {sum(e['bytes'] for e in entries)} bytes")
