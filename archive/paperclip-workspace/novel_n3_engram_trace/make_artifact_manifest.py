#!/usr/bin/env python3
"""Hash every frozen N3 handoff file except this manifest itself."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "generated" / "artifact_manifest.json"
RESIDUALS = [
    "Public synthetic token IDs and row values; no trained checkpoint.",
    "Actual candidate consumer deadlines and buffer lifetimes are unmeasured.",
    "Historical service evidence covers one card/session and does not calibrate a new card or candidate LBA.",
    "No whole-model memory fit, model-quality result, emulator execution, or new physical run.",
]

files = []
for path in sorted(p for p in ROOT.rglob("*") if p.is_file()):
    if (path == MANIFEST or "__pycache__" in path.parts
            or ".paperclip-artifact" in path.parts
            or path.name == "packet_verify" or path.suffix == ".zip"):
        continue
    data = path.read_bytes()
    files.append({
        "path": path.relative_to(ROOT).as_posix(),
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    })

record = {
    "schema": "tensor64.engram_n3.artifact-manifest.v1",
    "label": "HOST / ANALYTIC / UNCLEAN",
    "purpose": "Hash pins for the complete N3 workspace handoff; the source manifest retains source and rights provenance.",
    "self_hash_excluded": True,
    "files": files,
    "residuals": RESIDUALS,
}
MANIFEST.write_text(json.dumps(record, indent=2) + "\n")
print(json.dumps({"label": record["label"], "file_count": len(files), "manifest": str(MANIFEST)}))
