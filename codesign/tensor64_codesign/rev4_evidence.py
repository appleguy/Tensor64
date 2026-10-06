"""Rebuild the accepted schema-17 rev4 normalized evidence union from raw captures."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from .evidence import ingest_capture_bundle
from .manifests import load_json
from .scoped_union import REV4_SCOPE_ORDER, ScopedUnionError, validate_rev4_scoped_union


class Rev4EvidenceError(ValueError):
    """Raised when the accepted rev4 evidence workflow cannot be reproduced."""


def build_rev4_evidence(
    *,
    repo_root: Path,
    config_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    config = load_json(config_path)
    if config.get("schema") != "tensor64.rev4_accepted_scopes.v1":
        raise Rev4EvidenceError("unsupported rev4 accepted-scope config schema")
    scope_paths = config.get("scopes")
    if not isinstance(scope_paths, dict) or set(scope_paths) != set(REV4_SCOPE_ORDER):
        raise Rev4EvidenceError(
            "rev4 accepted-scope config must name exactly: "
            + ", ".join(REV4_SCOPE_ORDER)
        )
    profile_path = repo_root / config["profile_manifest"]
    if not profile_path.is_file():
        raise Rev4EvidenceError(f"missing profile manifest: {profile_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    scopes: dict[str, list[dict[str, Any]]] = {}
    normalized_inputs: dict[str, Any] = {}
    for scope in REV4_SCOPE_ORDER:
        capture_dir = repo_root / scope_paths[scope]
        telemetry_path = capture_dir / "telemetry.txt"
        metadata_path = capture_dir / "metadata.json"
        if not telemetry_path.is_file() or not metadata_path.is_file():
            raise Rev4EvidenceError(f"{scope}: incomplete accepted capture bundle {capture_dir}")
        normalized_path = output_dir / f"{scope}.jsonl"
        scopes[scope] = ingest_capture_bundle(
            telemetry_path,
            profile_path,
            source_kind="physical",
            capture_state="complete",
            output_path=normalized_path,
            metadata_path=metadata_path,
        )
        normalized_inputs[scope] = {
            "capture_dir": str(capture_dir.relative_to(repo_root)),
            "telemetry_sha256": hashlib.sha256(telemetry_path.read_bytes()).hexdigest(),
            "metadata_sha256": hashlib.sha256(metadata_path.read_bytes()).hexdigest(),
            "normalized_path": normalized_path.name,
            "normalized_sha256": hashlib.sha256(normalized_path.read_bytes()).hexdigest(),
        }

    try:
        result = validate_rev4_scoped_union(scopes)
    except ScopedUnionError as exc:
        raise Rev4EvidenceError(str(exc)) from exc

    union_path = output_dir / "all.jsonl"
    union_path.write_text(
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in result["records"]),
        encoding="utf-8",
    )
    manifest = dict(result["manifest"])
    manifest.update({
        "config": str(config_path.relative_to(repo_root)),
        "profile_manifest": str(profile_path.relative_to(repo_root)),
        "inputs": normalized_inputs,
        "output": union_path.name,
        "output_sha256": hashlib.sha256(union_path.read_bytes()).hexdigest(),
    })
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        "manifest": manifest,
        "manifest_path": manifest_path,
        "union_path": union_path,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root",
        default=".",
        help="Tensor64 checkout root; defaults to the current directory",
    )
    parser.add_argument(
        "--config",
        default="codesign/configs/evidence/rev4-accepted-scopes.json",
    )
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    config_path = (repo_root / args.config).resolve()
    output_dir = Path(args.output_dir).resolve()
    try:
        result = build_rev4_evidence(
            repo_root=repo_root,
            config_path=config_path,
            output_dir=output_dir,
        )
    except (OSError, KeyError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    manifest = result["manifest"]
    print(json.dumps({
        "manifest": str(result["manifest_path"]),
        "output": str(result["union_path"]),
        "row_count": manifest["row_count"],
        "hardware_profile_id": manifest["hardware_profile_id"],
        "run_ids": manifest["run_ids"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
