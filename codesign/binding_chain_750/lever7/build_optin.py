#!/usr/bin/env python3
"""Isolated opt-in G3 4x2 split-ring physical builder (no hardware use).

With no lever7 flag, calls the canonical builder unchanged. With the flag,
intercepts only the generated main.c write, and patches the sibling ring
scheduler AFTER all upstream G3 source staging has completed.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
BUILDER = ROOT / "scripts/build_g3_stream_decoder_v1.py"
sys.path.insert(0, str(ROOT))
from codesign.binding_chain_750.lever7 import stage_ring


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    on = "--g3-split-ring-4x2" in sys.argv[1:]
    args = [arg for arg in sys.argv[1:] if arg != "--g3-split-ring-4x2"]
    if "--output-root" not in args or args.count("--output-root") != 1:
        raise SystemExit("exactly one --output-root required")
    i = args.index("--output-root")
    if i + 1 >= len(args):
        raise SystemExit("missing output root")
    out = Path(args[i + 1]).resolve()
    if not out.is_relative_to(HERE):
        raise SystemExit("all outputs must stay under lever7/")
    if on and not {"--g3-sustained", "--g3-physical", "--g3-t75"}.issubset(args):
        raise SystemExit("4x2 ring requires guarded physical sustained T75")
    patches = {"main": 0, "sched": 0}
    original_write = Path.write_bytes

    def staged_write(path: Path, data: bytes):
        if (on and path.name == "main.c" and path.parent.name == "e2e_decoder_v1"
                and out in path.parents and "source" in path.parts):
            if patches["main"] or patches["sched"]:
                raise ValueError("main or ring already patched")
            ring = path.with_name("x5v6_ring_sched.h")
            if not ring.is_file():
                # First main.c copy runs before the ring header is copied.
                # The final G3-generated main.c write occurs after all staging.
                return original_write(path, data)
            original_write(ring, stage_ring.patch_sched(ring.read_text()).encode())
            patches["sched"] += 1
            data = stage_ring.patch_main(data.decode()).encode()
            patches["main"] += 1
        return original_write(path, data)

    try:
        if on:
            Path.write_bytes = staged_write
        sys.argv = [str(BUILDER), *args]
        runpy.run_path(str(BUILDER), run_name="__main__")
    finally:
        Path.write_bytes = original_write
    if on and patches != {"main": 1, "sched": 1}:
        raise SystemExit(f"staging failed closed: {patches}")
    target = out / "g5l2"
    man = target / "manifest.json"
    metadata = json.loads(man.read_text())
    if on:
        from scripts import x5v6_moe
        fs = target / "build/obj/fsroot/x5v6_core_0.bin"
        records = x5v6_moe.validate_group(fs.read_bytes(), 10, 640)
        shared = max(record["shared_bytes"] for record in records)
        expert = max(record["expert_bytes"] for record in records)
        geometry = metadata["geometry"]
        old_ring = geometry["ring_bytes"]
        if geometry["slots"] != 3 or geometry["slot_bytes"] != shared + expert:
            raise ValueError("unrecognized baseline ring geometry")
        ring = 4 * shared + 2 * expert
        geometry.update(slots=4, expert_slots=2, shared_slot_bytes=shared,
                        expert_slot_bytes=expert, ring_bytes=ring,
                        slot_bytes=shared, ring_delta_bytes=ring - old_ring,
                        slot_rule="shared k%4 retires after last shared FFN-down; expert k%2 retires after last expert-down; both gates required before full load k finalizes")
        metadata["g3_runtime"].update(ring_slots=4, expert_slots=2,
                                      ring_layout="independent-shared4-expert2",
                                      physical_fit="UNVERIFIED: host RDRAM estimate only")
        metadata["rdram_estimated_bytes"] += ring - old_ring
        man.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    checks = {}
    for name in ("main.c", "x5v6_ring_sched.h"):
        path = target / "source/benchmarks/n64/e2e_decoder_v1" / name
        checks[name] = sha(path)
    result = {"enabled": on, "staging_counts": patches,
              "build_script_sha256": sha(BUILDER),
              "stager_sha256": sha(Path(stage_ring.__file__)),
              "compiled_source_sha256": checks,
              "rom_sha256": sha(target / "x5v6_g5l2.z64"),
              "geometry": metadata["geometry"], "rdram_limit_bytes": metadata["rdram_limit_bytes"],
              "physical_console": "NOT RUN",
              "build_root": str(out)}
    (out / "lever7-build.json").write_text(json.dumps(result, indent=2) + "\n")
    print("lever7 build:", json.dumps({k: result[k] for k in
          ("enabled", "staging_counts", "rom_sha256")}, indent=2))


if __name__ == "__main__":
    main()
