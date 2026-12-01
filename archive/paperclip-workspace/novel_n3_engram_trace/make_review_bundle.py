#!/usr/bin/env python3
"""Build a compact Lead review archive without source snapshots or raw captures."""
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "n3_review_bundle.zip"
PAYLOAD = [
    "README.md", "report.md", "LEAD_RECIPE.md",
    "replay.py", "service_replay.py", "verify_capture.py", "verify_torch_indices.py",
    "packet_verify.c", "playback_main.c", "build_playback.py",
    "make_artifact_manifest.py", "make_review_bundle.py",
    "test_replay.py", "test_playback.py",
    "host_stubs/libdragon.h", "host_stubs/libcart/cart.h", "host_stubs/stubs.c",
    "generated/artifact_manifest.json", "generated/source_manifest.json",
    "generated/rom_manifest.json", "generated/validation.json",
    "generated/fixtures.json", "generated/demand.csv", "generated/demand_results.json",
    "generated/naive34.trace.jsonl", "generated/packed15.trace.jsonl",
    "generated/naive34.packet", "generated/packed15.packet",
    "generated/naive34.sectors", "generated/packed15.sectors",
    "generated/service_samples.json", "generated/service_replay_results.json",
    "generated/long_domain_intervals.json", "generated/tail_domain_metadata.json",
    "generated/playback_schedule.json", "generated/torch_parity.json",
    "generated/c_naive_validation.json", "generated/c_packed_validation.json",
    "rom_build/naive34_serial/n3_naive34_serial.z64",
    "rom_build/naive34_short_bram/n3_naive34_short_bram.z64",
    "rom_build/packed15_serial/n3_packed15_serial.z64",
    "rom_build/packed15_short_bram/n3_packed15_short_bram.z64",
]

entries = []
for rel in PAYLOAD:
    path = ROOT / rel
    data = path.read_bytes()
    entries.append({
        "path": rel,
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    })
manifest = {
    "schema": "tensor64.engram_n3.review-bundle.v1",
    "label": "HOST / ANALYTIC / PHYS-source / UNCLEAN",
    "purpose": "Compact review of address/deadline outputs and HOST-only ROMs.",
    "source_snapshots_included": False,
    "raw_physical_captures_included": False,
    "event_shard_directory_included": False,
    "omissions": [
        "Canonical source snapshots remain in the assigned workspace and are pinned by generated/source_manifest.json.",
        "Per-scenario compressed event shards remain in the assigned workspace and are pinned by generated/artifact_manifest.json.",
        "Private raw physical captures were not copied into the workspace or archive.",
    ],
    "files": entries,
    "residuals": [
        "Synthetic rows and token IDs; no trained checkpoint.",
        "Candidate deadlines and complete buffer lifetimes remain unmeasured.",
        "No emulator execution, console run, or N64 timing claim.",
    ],
}
with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
    for rel in PAYLOAD:
        archive.write(ROOT / rel, rel)
    archive.writestr("bundle_manifest.json", json.dumps(manifest, indent=2) + "\n")
with zipfile.ZipFile(OUT) as archive:
    assert archive.testzip() is None
    assert "bundle_manifest.json" in archive.namelist()
print(json.dumps({
    "label": manifest["label"],
    "payload_files": len(entries),
    "archive": str(OUT),
    "archive_bytes": OUT.stat().st_size,
    "archive_sha256": hashlib.sha256(OUT.read_bytes()).hexdigest(),
}))
