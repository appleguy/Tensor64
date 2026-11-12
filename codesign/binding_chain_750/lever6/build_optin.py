#!/usr/bin/env python3
"""Build isolated G3 PI experiments; without lever6 flags, call canonical builder unchanged."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
BUILDER = ROOT / "scripts/build_g3_stream_decoder_v1.py"
MAIN = ROOT / "benchmarks/n64/heldout_x5_v6/x5v6_main.c"
EDGE = ROOT / "benchmarks/n64/g3_champ16k_runtime_v1/edge_capture.h"
sys.path.insert(0, str(ROOT))
from codesign.binding_chain_750.lever6 import stage_pi


def main():
    probe = "--g3-pi-cause-probe" in sys.argv[1:]
    wake = "--g3-pi-route-wakeup" in sys.argv[1:]
    args = [a for a in sys.argv[1:] if a not in
            ("--g3-pi-cause-probe", "--g3-pi-route-wakeup")]
    if args.count("--output-root") != 1 or args.index("--output-root") + 1 >= len(args):
        raise SystemExit("exactly one --output-root is required")
    out = Path(args[args.index("--output-root") + 1]).resolve()
    if not out.is_relative_to(HERE):
        raise SystemExit("output root must stay in lever6")
    if probe or wake:
        if not {"--g3-sustained", "--g3-physical", "--g3-t75"}.issubset(args):
            raise SystemExit("lever6 flags require guarded physical sustained T75")
    if probe:
        incompatible = ("--g3-edge-token-events", "--g3-edge-ring-probe",
                        "--g3-edge-token-summary", "--g3-edge-group-count",
                        "--g3-edge-stage-acc", "--g3-resource-sample")
        if any(a in args for a in incompatible):
            raise SystemExit("PI cause probe exclusively owns the diagnostic event mode")
        args.extend(("--g3-edge-trace", "--g3-edge-ring-probe"))
    counts = {"main": 0, "edge": 0}
    hashes = {}
    original_read_text, original_read_bytes = Path.read_text, Path.read_bytes
    from scripts import build_heldout_x5_v6 as upstream
    original_strip_router = upstream.strip_router_defer_optin
    def retain_dead_router_anchor(raw: str) -> str:
        # The shared ring-probe stager expects both sides of an ifdef, but
        # normal G3 strips the inactive P3 router branch before it runs.
        # Reintroduce that one branch as a diagnostic-only dead #if 0 stub.
        stripped = original_strip_router(raw)
        anchor = "    if (tok >= E_CTX || !stream.route_ready[tok]) return false;"
        if stripped.count(anchor) != 1:
            raise ValueError("source router probe anchor drift")
        dummy = ("#if 0 /* lever6 diagnostic: branch stripped upstream */\n"
                 "    if (tok >= E_CTX || !route_known(tok, load_group(k) * 2 + l)) return false;\n"
                 "#endif\n")
        return stripped.replace(anchor, dummy + anchor, 1)

    def read_text(path, *a, **kw):
        raw = original_read_text(path, *a, **kw)
        if path == MAIN and (probe or wake):
            if probe:
                raw = stage_pi.probe_main(raw)
            if wake:
                raw = stage_pi.route_wakeup(raw)
            counts["main"] += 1
            hashes["main"] = hashlib.sha256(raw.encode()).hexdigest()
        return raw

    def read_bytes(path, *a, **kw):
        raw = original_read_bytes(path, *a, **kw)
        if path == EDGE and probe:
            raw = stage_pi.probe_header(raw)
            counts["edge"] += 1
            hashes["edge"] = hashlib.sha256(raw).hexdigest()
        return raw

    try:
        if probe or wake:
            Path.read_text = read_text
            Path.read_bytes = read_bytes
        if probe:
            upstream.strip_router_defer_optin = retain_dead_router_anchor
        sys.argv = [str(BUILDER), *args]
        runpy.run_path(str(BUILDER), run_name="__main__")
    finally:
        Path.read_text, Path.read_bytes = original_read_text, original_read_bytes
        upstream.strip_router_defer_optin = original_strip_router
    if (probe and not counts["edge"]) or ((probe or wake) and not counts["main"]):
        raise SystemExit("opt-in build did not stage all requested templates")
    out.mkdir(parents=True, exist_ok=True)
    (out / "lever6-build.json").write_text(json.dumps({
        "probe": probe, "route_wakeup": wake,
        "builder_sha256": hashlib.sha256(original_read_bytes(BUILDER)).hexdigest(),
        "stager_sha256": hashlib.sha256(original_read_bytes(Path(stage_pi.__file__))).hexdigest(),
        "counts": counts, "staged_hashes": hashes,
        "other_runtime_changes": "none",
        "hardware": "not run: build artifacts only"
    }, indent=2) + "\n")
    print("lever6 staged:", counts, hashes)


if __name__ == "__main__":
    main()
