#!/usr/bin/env python3
"""Isolated opt-in G3 source staging without editing the production builder.

--g3-rsp-vector-vsum: intercept ONLY the two immutable builder templates
in memory. The real builder stages, hashes, assembles and links them as usual.
No flag: original builder and ROM semantics; no monkey patch installed.
The later, numerically different softmax/head options deliberately fail closed
until an RSP-vs-C validation and a nonnegative critical-path Tick result.
"""
from pathlib import Path
import hashlib
import json
import runpy
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
BUILDER = ROOT / "scripts/build_g3_stream_decoder_v1.py"
CORE = ROOT / "benchmarks/n64/g3_champ16k_runtime_v1"
SRC = {
    CORE / "rsp_attention_kv_sched.S": "rsp",
    CORE / "attention_pipeline.h": "pipeline",
}

def main() -> None:
    flags = {"--g3-rsp-vector-vsum", "--g3-rsp-softmax", "--g3-rsp-fused-head"}
    enabled = [f for f in flags if f in sys.argv[1:]]
    if len(enabled) > 1: raise SystemExit("choose one G3 RSP lever3 rung at a time")
    if enabled and enabled[0] != "--g3-rsp-vector-vsum":
        raise SystemExit(enabled[0] + " blocked: uncertified RSP-vs-C numerics; "
                         "existing Tick prices a regression, see lever3/RESULT.md")
    args = [arg for arg in sys.argv[1:] if arg not in flags]
    if args.count("--output-root") != 1 or args.index("--output-root") + 1 >= len(args):
        raise SystemExit("pass exactly one --output-root under lever3")
    out = Path(args[args.index("--output-root") + 1]).resolve()
    if not out.is_relative_to(Path(__file__).resolve().parent):
        raise SystemExit("output-root must be inside lever3 before build")
    if not enabled:
        sys.argv = [str(BUILDER), *args]
        runpy.run_path(str(BUILDER), run_name="__main__")
        return
    if not {"--g3-sustained", "--g3-physical", "--g3-t75"}.issubset(args):
        raise SystemExit("--g3-rsp-vector-vsum requires guarded physical sustained T75 build")
    from codesign.binding_chain_750.lever3 import stage_vsum
    original = Path.read_bytes
    counts = {"rsp": 0, "pipeline": 0}
    hashes = {}
    def read_patched(self: Path) -> bytes:
        blob = original(self)
        kind = SRC.get(self)
        if kind:
            transformed = (stage_vsum.patch_rsp(blob) if kind == "rsp"
                           else stage_vsum.patch_pipeline(blob))
            counts[kind] += 1
            hashes[kind] = hashlib.sha256(transformed).hexdigest()
            return transformed
        return blob
    try:
        # Keep hook active only for the single in-process builder invocation.
        Path.read_bytes = read_patched
        sys.argv = [str(BUILDER), *args]
        runpy.run_path(str(BUILDER), run_name="__main__")
    finally:
        Path.read_bytes = original
    if not all(counts.values()):
        raise SystemExit("builder did not stage both required RSP/CPU files")
    (out / "vsum-staging.json").write_text(json.dumps({
        "flag": "--g3-rsp-vector-vsum",
        "modified_templates": hashes,
        "staging_reads": counts,
        "stager_sha256": hashlib.sha256(original(Path(stage_vsum.__file__))).hexdigest(),
        "builder": str(BUILDER),
    }, indent=2) + "\n")
    print("VSum staging applied:", counts, hashes)

if __name__ == "__main__":
    main()
