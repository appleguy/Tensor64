#!/usr/bin/env python3
"""Zero-write, native-Windows admission check for a matched English/facts CUDA arm.

Rejects busy GPUs, low E:/output disk headroom, changed binary receipts, or
unrecognized corpus/tokenizer. This does NOT reserve resources or start training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

GIB = 1024 ** 3
MIB = 1024 ** 2
TOKENIZER_SHA = "1e2fcb265493ce7ae4231d4501e671123e0d946fdbeda24c87ed3b4968e3cb66"
ARMS = {
    "conservative": {
        "manifest": "3eba0e040a7dda108983bba79c18dd0fa8ddf84a9367d75be188c4d63001036b",
        "dir": "english_facts_conservative_v1",
    },
    "refined": {
        "manifest": "8057f157bff7cba2a1c30b9ba3864b20abfc4baf31e1e172db8bf76e8caca7ce",
        "dir": "english_facts_refined_v2",
    },
}
MIN_GPU_FREE_MIB = 16384
MIN_E_FREE_GIB = 40
MIN_OUTPUT_FREE_AFTER_GIB = 5
OUTPUT_RESERVATION_GIB = 8


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(4 * MIB), b""):
            h.update(block)
    return h.hexdigest()


def admission_reasons(
    *, gpu_free_mib: int, e_free_bytes: int, output_free_bytes: int,
    same_volume: bool, active_trainers: list[str],
) -> list[str]:
    failures = []
    if gpu_free_mib < MIN_GPU_FREE_MIB:
        failures.append(f"GPU available {gpu_free_mib} MiB < {MIN_GPU_FREE_MIB} MiB admission threshold")
    if e_free_bytes < MIN_E_FREE_GIB * GIB:
        failures.append("E: below protected 40 GiB corpus reserve")
    # Output reservation must not consume the protected E: corpus reserve.
    required = OUTPUT_RESERVATION_GIB * GIB + MIN_OUTPUT_FREE_AFTER_GIB * GIB
    if output_free_bytes < required:
        failures.append("Output volume lacks 8 GiB per-arm checkpoint allowance plus 5 GiB reserve")
    if same_volume and output_free_bytes - OUTPUT_RESERVATION_GIB * GIB < MIN_E_FREE_GIB * GIB:
        failures.append("Output on E: would violate protected corpus reserve")
    if active_trainers:
        failures.append("Competing CUDA training process(es): " + "; ".join(active_trainers))
    return failures


def verify_receipt(data_root: Path, tokenizer_json: Path, arm: str) -> dict:
    manifest = data_root / "build_manifest.json"
    if (not manifest.is_file() or manifest.is_symlink() or
            sha(manifest) != ARMS[arm]["manifest"]):
        raise RuntimeError("Compiled build manifest SHA mismatch")
    if (not tokenizer_json.is_file() or tokenizer_json.is_symlink() or
            sha(tokenizer_json) != TOKENIZER_SHA):
        raise RuntimeError("Frozen tokenizer SHA mismatch")
    m = json.loads(manifest.read_text())
    if (m.get("schema") != "t64-private-document-disjoint-corpus-v2" or
            m.get("source_group_split_verified") is not True or
            m.get("training_tokenizer_changed") is not False or
            not m.get("programming_document_quarantine_sha256") or
            m.get("near_duplicate_or_source_family_overlap_certified") is not False):
        raise RuntimeError("Corpus did not pass data/provenance policy")
    if not set(m["token_counts"]).issubset({"general:train", "general:val",
                                           "reasoning:train", "reasoning:val"}):
        raise RuntimeError("Corpus includes non-English/facts families")
    nbytes = 0
    for name, entry in m["files"].items():
        if Path(name).name != name or name in (".", ".."):
            raise RuntimeError("Unsafe filename in corpus manifest")
        path = data_root / name
        if (not path.is_file() or path.is_symlink() or
                path.stat().st_size != entry["bytes"] or
                sha(path) != entry["sha256"]):
            raise RuntimeError("Compiled SHA failure: " + name)
        nbytes += entry["bytes"]
    return {"manifest_sha256": ARMS[arm]["manifest"],
            "tokenizer_sha256": TOKENIZER_SHA,
            "validated_data_bytes": nbytes,
            "train_tokens": sum(v for k, v in m["token_counts"].items() if k.endswith(":train"))}


def gpu_status() -> tuple[int, int]:
    result = subprocess.run(
        ["nvidia-smi", "-i", os.environ.get("T64_QUEUE_GPU") or os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0],
         "--query-gpu=memory.free,memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True, timeout=15,
    )
    rows = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if len(rows) != 1:
        raise RuntimeError("Expected exactly one admitted GPU")
    available, used = map(int, rows[0].split(","))
    return available, used


def competing_trainers() -> list[str]:
    # WDDM hides many GPU allocations. Process check is advisory and the
    # free-memory threshold remains mandatory even if no CUDA PID is shown.
    command = ("Get-CimInstance Win32_Process | Where-Object {"
               "$_.CommandLine -match 'train_t64cs\\.py|train_existing_assistant_sft_v2\\.py|torchrun|"
               "train_collision_aware_engram_lm_pilot\\.py|train_english_facts_matched_v1\\.py' } | "
               "Select-Object ProcessId,Name,CommandLine | ConvertTo-Json -Compress")
    p = subprocess.run(["powershell", "-NoProfile", "-Command", command],
                       capture_output=True, text=True, check=True, timeout=20)
    if not p.stdout.strip():
        return []
    rows = json.loads(p.stdout)
    if isinstance(rows, dict):
        rows = [rows]
    # Windows venv Python can launch a parent python.exe wrapper in addition to
    # the active interpreter. Neither is an independent trainer; sibling
    # Python processes still count as competing jobs.
    own_pids = {os.getpid(), os.getppid()}
    return [str(r["ProcessId"]) + ":" + str(r["Name"]) for r in rows
            if int(r["ProcessId"]) not in own_pids
            and str(r["Name"]).lower() not in ("powershell.exe", "pwsh.exe")]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", choices=list(ARMS), required=True)
    ap.add_argument("--cache-root", type=Path, required=True)
    ap.add_argument("--tokenizer-json", type=Path, required=True)
    ap.add_argument("--output-root", type=Path, required=True)
    args = ap.parse_args()
    report: dict = {"schema": "t64-english-facts-CUDA-admission-v1",
                    "arm": args.arm, "training_started": False, "admitted": False}
    try:
        if sys.platform != "win32":
            raise RuntimeError("Admit only native WRX80 Windows CUDA")
        data_root = args.cache_root / ARMS[args.arm]["dir"]
        if not args.output_root.is_dir() or args.output_root.is_symlink():
            raise RuntimeError("Output root must be an existing nonsymlink directory")
        report["source"] = verify_receipt(data_root, args.tokenizer_json, args.arm)
        gpu_free, gpu_used = gpu_status()
        cache_disk = shutil.disk_usage(args.cache_root)
        out_disk = shutil.disk_usage(args.output_root)
        same_drive = args.cache_root.drive.upper() == args.output_root.drive.upper()
        live = competing_trainers()
        report["resources"] = {
            "gpu_free_mib": gpu_free, "gpu_used_mib": gpu_used,
            "cache_free_gib": round(cache_disk.free / GIB, 2),
            "output_free_gib": round(out_disk.free / GIB, 2),
            "output_reservation_gib": OUTPUT_RESERVATION_GIB,
            "active_trainers": live,
        }
        report["blockers"] = admission_reasons(
            gpu_free_mib=gpu_free, e_free_bytes=cache_disk.free,
            output_free_bytes=out_disk.free,
            same_volume=same_drive, active_trainers=live,
        )
        report["admitted"] = not report["blockers"]
    except Exception as exc:
        report["blockers"] = [type(exc).__name__ + ": " + str(exc)]
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    return 0 if report["admitted"] else 2


if __name__ == "__main__":
    sys.exit(main())
