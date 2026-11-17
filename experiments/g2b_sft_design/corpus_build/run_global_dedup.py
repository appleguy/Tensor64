#!/usr/bin/env python3
"""Run resumable exact, near-duplicate, and quality stages over schema5 manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

EXPECTED_CURRENT = (
    "candidate.p2.jsonl",
    "candidate.retro.jsonl",
    "candidate.cosmopedia.jsonl",
    "candidate.fineweb.jsonl",
    "candidate.dclm.jsonl",
)


def collect_manifests(root: Path) -> list[Path]:
    """Return stable fit-first inputs, excluding the superseded P2 subset."""
    fit_root, nonfit_root = root / "fit", root / "nonfit"
    missing = [str(path) for path in (fit_root, nonfit_root) if not path.is_dir()]
    if missing:
        raise FileNotFoundError(", ".join(missing))
    candidates = sorted(
        path for tree in (fit_root, nonfit_root)
        for path in tree.rglob("*.jsonl")
        if path.stat().st_size > 0
        and not ("current_p2" in path.relative_to(nonfit_root).parts
                 if path.is_relative_to(nonfit_root) else False)
    )
    expected = root / "nonfit" / "current_mix"
    absent = [name for name in EXPECTED_CURRENT if not (expected / name).is_file()
              or (expected / name).stat().st_size == 0]
    if absent:
        raise RuntimeError(f"current-mix tokenization incomplete: {', '.join(absent)}")
    if len(candidates) != len(set(candidates)):
        raise RuntimeError("duplicate manifest path")
    return candidates


def atomic_json(path: Path, value: object) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def run_stage(name: str, command: list[str], log_path: Path, marker: Path,
              manifest_hash: str, summary: dict[str, object]) -> None:
    if marker.exists():
        prior = json.loads(marker.read_text(encoding="utf-8"))
        if prior.get("manifest_sha256") != manifest_hash:
            raise RuntimeError(f"{name} checkpoint belongs to another manifest list")
        summary[name] = prior
        return
    if Path(command[command.index("-out") + 1]).exists():
        raise RuntimeError(f"{name} output exists without a completion receipt; archive it before retry")
    with log_path.open("a", encoding="utf-8") as log:
        start = time.monotonic()
        log.write(f"command: {json.dumps(command)}\n")
        log.flush()
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        elapsed = round(time.monotonic() - start, 2)
    receipt = {"manifest_sha256": manifest_hash, "wall_seconds": elapsed,
               "log": str(log_path)}
    atomic_json(marker, receipt)
    summary[name] = receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-root", type=Path,
                        default=Path("/Volumes/NVM/Tensor64-Private/working/corpus-build-20261117/manifests/schema5"))
    parser.add_argument("--private-root", type=Path,
                        default=Path("/Volumes/NVM/Tensor64-Private/working/corpus-build-20261117"))
    parser.add_argument("--vault-root", type=Path,
                        default=Path("/Volumes/Vault/Tensor64/corpus-build-20261117"))
    parser.add_argument("--dedup-bin", type=Path,
                        default=Path("/Volumes/Vault/Tensor64/corpus-build-20261117/dedup/dedup"))
    args = parser.parse_args(argv)
    try:
        paths = collect_manifests(args.manifest_root)
        args.private_root.mkdir(parents=True, exist_ok=True)
        (args.private_root / "dedup").mkdir(parents=True, exist_ok=True)
        (args.private_root / "logs").mkdir(parents=True, exist_ok=True)
        (args.vault_root / "dedup" / "tmp").mkdir(parents=True, exist_ok=True)
        paths_text = "".join(f"{path}\n" for path in paths)
        manifest_hash = hashlib.sha256(paths_text.encode()).hexdigest()
        path_file = args.private_root / "dedup" / "global_manifest_paths.txt"
        tmp = path_file.with_suffix(".txt.tmp")
        tmp.write_text(paths_text, encoding="utf-8")
        os.replace(tmp, path_file)
        out = args.private_root / "dedup"
        logs = args.private_root / "logs"
        markers = out / "checkpoints"
        markers.mkdir(exist_ok=True)
        summary: dict[str, object] = {
            "manifest_sha256": manifest_hash, "manifest_count": len(paths),
            "manifests": str(path_file), "stages": {},
        }
        common = [str(path) for path in paths]
        run_stage("exact", [str(args.dedup_bin), "exact", "-out", str(out / "global_exact.jsonl"),
                  "-pairs", str(out / "global_exact_pairs.json"), "-tmp",
                  str(args.vault_root / "dedup" / "tmp"), "-parts", "64", *common],
                  logs / "global_exact_20261117.log", markers / "exact.json", manifest_hash,
                  summary["stages"])
        run_stage("near", [str(args.dedup_bin), "near", "-exact", str(out / "global_exact.jsonl"),
                  "-out", str(out / "global_near.jsonl"), "-bands", "16", "-rows", "8",
                  "-threshold", "0.8", "-workers", "0", *common],
                  logs / "global_near_20261117.log", markers / "near.json", manifest_hash,
                  summary["stages"])
        run_stage("quality", [str(args.dedup_bin), "quality", "-out", str(out / "global_quality.jsonl"),
                  "-samples", str(args.vault_root / "dedup" / "quality_samples"),
                  "-workers", "0", *common],
                  logs / "global_quality_20261117.log", markers / "quality.json", manifest_hash,
                  summary["stages"])
        run_stage("merge", [str(args.dedup_bin), "merge", "-exact", str(out / "global_exact.jsonl"),
                  "-near", str(out / "global_near.jsonl"), "-quality", str(out / "global_quality.jsonl"),
                  "-out", str(out / "global_status.jsonl"), *common],
                  logs / "global_merge_20261117.log", markers / "merge.json", manifest_hash,
                  summary["stages"])
        atomic_json(out / "global_run_summary.json", summary)
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"run_global_dedup: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
