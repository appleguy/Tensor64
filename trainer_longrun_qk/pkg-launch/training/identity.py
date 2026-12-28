"""Run identity checks. No torch import: safe to use before the trainer environment is set."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

from n1stack.graph import arm_of
from n1stack.manifest import file_sha256 as sha256_file

GRAPH_NAME = "model.keras.json"
RESOLVED_NAME = "resolved.json"


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def run_id_of(resolved: dict) -> str:
    """Same canonical form as n1stack.study.resolve: every key except run_id."""
    body = {k: v for k, v in resolved.items() if k != "run_id"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256_bytes(canonical.encode("utf-8"))


def atomic_write(dest: Path, payload: bytes):
    """Write a temporary sibling, fsync it, then rename. The destination is never partial."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, prefix="." + dest.name + ".", suffix=".tmp",
                                     delete=False) as tmp:
        name = tmp.name
        try:
            tmp.write(payload)
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            Path(name).unlink(missing_ok=True)
            raise
    try:
        os.replace(name, dest)
    finally:
        Path(name).unlink(missing_ok=True)


def atomic_json(dest: Path, data: dict):
    atomic_write(dest, (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode())


def check_data(data_dir: Path, resolved: dict, *, full_hash: bool = True) -> dict:
    """Check the packed-data manifest and train.npy against the resolved study. Returns facts."""
    import numpy as np

    info = resolved["data"]
    splice = info.get("splice")
    if splice is not None:
        from .lineage import load_overlay, splice_digest, validate_overlay, validate_splice_spec
        validate_splice_spec(splice)
        data_dir = Path(splice["base"])
    manifest_path = Path(data_dir) / "manifest.json"
    manifest_sha = sha256_file(manifest_path)
    if manifest_sha != resolved["data_sha"]:
        raise ValueError("data manifest digest differs from resolved.json")
    if splice is not None and manifest_sha != splice["base_manifest_sha"]:
        raise ValueError("base manifest digest differs from splice spec")
    manifest = json.loads(manifest_path.read_bytes())
    from n1data import LONG_DOCUMENTS
    from n1data.corpus import HOLDOUT_SHA
    from n1data import indexed, matched
    if (info.get("packing") == matched.PACKING or manifest.get("format") == matched.PACKING
            or "T64_VOCAB_SIZE" in resolved.get("env", {})):
        if not full_hash or info.get("packing") != matched.PACKING or manifest.get("format") != matched.PACKING:
            raise ValueError("Matched S1 training requires its original data and full hashes")
        return matched.verify(Path(data_dir), resolved)
    if info.get("packing") == indexed.PACKING or manifest.get("format") == indexed.PACKING:
        if (info.get("packing") != indexed.PACKING or info.get("order") != "native-shuffle"
                or resolved.get("variant") != "ce" or "distillation" in resolved or not full_hash
                or info.get("path") != str(data_dir) or info.get("carry") != 0
                or resolved["updates"] != manifest.get("steps")):
            raise ValueError("native indexes require an ordinary, full-hash training recipe")
        indexed.verify(Path(data_dir), manifest, deep=True)
        facts = dict(manifest_sha=manifest_sha, rows=manifest["rows"], full_hash=True,
                     train_sha=manifest_sha, packing=indexed.PACKING, version=indexed.VERSION)
        if "educational_mix" in info:
            from n1data.educational import substitutions
            plan = info["educational_mix"]
            if (splice is not None or plan["start"] != resolved["lineage"]["parent_step"] * 64
                    or plan["stop"] != resolved["looks"][-1] * 64):
                raise ValueError("Educational mix must match the declared parent and stop")
            swaps = substitutions(plan, base_sha=manifest_sha, start=plan["start"],
                                  stop=plan["stop"], rows=manifest["rows"])
            facts.update(data_digest=plan["manifest_sha256"], replaced_rows=len(swaps))
        if splice is not None:
            overlay_rows, overlay_positions = load_overlay(splice, verify=True, mmap=True)
            validate_overlay(overlay_rows, overlay_positions, splice["start_row"], int(manifest["rows"]))
            facts["data_digest"] = splice_digest(splice)
        return facts
    if info.get("packing") == LONG_DOCUMENTS or manifest_sha == HOLDOUT_SHA:
        raise ValueError("historical long cut is audit-only")
    if (manifest["context"] != info["context"] or manifest["rows_per_step"] != info["global_rows"]
            or manifest["steps"] < resolved["updates"]):
        raise ValueError("data geometry or length differs from resolved.json")
    raw = Path(data_dir) / "train.npy"
    array = np.load(raw, mmap_mode="r", allow_pickle=False)
    if (tuple(array.shape[1:]) != (5, info["context"]) or array.shape[0] != manifest["train"]["rows"]
            or array.shape[0] != manifest["steps"] * manifest["rows_per_step"]):
        raise ValueError("train.npy shape differs from the manifest")
    if full_hash and sha256_file(raw) != manifest["train"]["sha256"]:
        raise ValueError("train.npy differs from the manifest hash")
    facts = dict(manifest_sha=manifest_sha, rows=int(array.shape[0]), full_hash=bool(full_hash),
                 train_sha=manifest["train"]["sha256"])
    if splice is not None:
        overlay_rows, overlay_positions = load_overlay(splice, verify=True, mmap=True)
        validate_overlay(overlay_rows, overlay_positions, splice["start_row"], int(array.shape[0]))
        facts["data_digest"] = splice_digest(splice)
    return facts


def check_arm(arm_dir: Path, expect_run_id: str | None = None) -> dict:
    """Verify graph bytes, resolved.json and their mutual consistency. Fails fast."""
    arm_dir = Path(arm_dir)
    graph = (arm_dir / GRAPH_NAME).read_bytes()
    resolved_bytes = (arm_dir / RESOLVED_NAME).read_bytes()
    resolved = json.loads(resolved_bytes)
    arm = arm_of(graph.decode())
    graph_bytes_sha = sha256_file(arm_dir / GRAPH_NAME)
    if graph_bytes_sha != resolved.get("graph_sha"):
        raise ValueError("graph_sha in resolved.json differs from the graph bytes")
    if resolved.get("arm") != arm:
        raise ValueError("resolved.json arm differs from the graph")
    if resolved.get("run_id") != run_id_of(resolved):
        raise ValueError("resolved.json run_id does not match its contents")
    if expect_run_id is not None and expect_run_id != resolved["run_id"]:
        raise ValueError("run_id differs from --expect-run-id")
    return dict(arm=arm, run_id=resolved["run_id"], graph=graph, resolved=resolved,
                graph_sha=graph_bytes_sha, resolved_sha=sha256_file(arm_dir / RESOLVED_NAME),
                # Combined binding: sha256 of graph bytes then resolved.json bytes.
                binding_sha=sha256_bytes(graph + resolved_bytes),
                revision=revision_fields(resolved))


def revision_fields(resolved: dict) -> dict:
    """Revision and binding fields carried from resolved.json into every output."""
    return dict(commit=resolved["commit"], data_sha=resolved["data_sha"],
                trainer_commit=resolved["model"]["commit"], trainer_tag=resolved["model"]["tag"])


def steady_summary(rows, first=115, last=222):
    """Summarise measured steps first..last from per-step rows (seconds exclude checkpoint I/O)."""
    import statistics

    chosen = [r for r in rows if first <= r["step"] <= last and r.get("seconds") is not None]
    if not chosen:
        return None
    seconds = [r["seconds"] for r in chosen]
    peaks = [r["peak_bytes"] for r in chosen if r.get("peak_bytes") is not None]
    return dict(first_step=first, last_step=last, steps=len(chosen),
                covered=[chosen[0]["step"], chosen[-1]["step"]],
                mean_s=statistics.fmean(seconds), median_s=statistics.median(seconds),
                targets_per_s=sum(r["valid_targets"] for r in chosen) / sum(seconds),
                peak_bytes=max(peaks) if peaks else None)
