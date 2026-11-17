#!/usr/bin/env python3
"""Join corpus stage receipts into the provenance-clean D640 fit manifest."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, TextIO

TOKENIZER_ID8 = "27ac228a"
TOKENIZER_SHA256 = "27ac228a3eb01c8935f70d715d4c0550a16afb563325157b7bf3e5742919c611"
RETRO_SOURCES = {"arcadertfm_machines", "pan_docs"}
QUALITY_THRESHOLDS = {
    "min_words": 50,
    "max_symbol_ratio": 0.20,
    "max_digit_ratio": 0.30,
    "max_repeated_line_ratio": 0.50,
    "max_non_ascii_ratio": 0.30,
    "min_english_stopword_ratio": 0.18,
    "max_ocr_garble_ratio": 0.25,
    "max_boilerplate_line_ratio": 0.20,
}


def _record(handle: TextIO, path: Path, label: str, line_no: int) -> dict[str, Any]:
    line = handle.readline()
    if not line:
        raise ValueError(f"{label} ended before {path}:{line_no}")
    try:
        value = json.loads(line)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label} malformed JSON at {path}:{line_no}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{label} record is not an object at {path}:{line_no}")
    return value


def _load_exact_by_doc_id(path: Path) -> dict[str, dict[str, Any]]:
    """Exact-stage output is partition-merged, so join it by ID, not line order."""
    records: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"exact stage malformed JSON at {path}:{line_no}: {exc}") from exc
            if not isinstance(record, dict) or not isinstance(record.get("doc_id"), str):
                raise ValueError(f"exact stage missing doc_id at {path}:{line_no}")
            doc_id = record["doc_id"]
            if doc_id in records:
                raise ValueError(f"duplicate exact-stage doc_id {doc_id}")
            records[doc_id] = record
    return records


def _check_eof(handle: TextIO, label: str) -> None:
    if handle.readline():
        raise ValueError(f"{label} contains extra records after input manifests ended")


def read_decontam_drops(path: Path) -> tuple[dict[str, dict[str, Any]], Counter[str]]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    drops: dict[str, dict[str, Any]] = {}
    reasons: Counter[str] = Counter()
    for source in manifest.get("sources", []):
        drop_path = Path(source["drops_file"])
        if not drop_path.is_absolute():
            drop_path = path.parent / drop_path
        with drop_path.open(encoding="utf-8") as stream:
            for line_no, line in enumerate(stream, 1):
                record = json.loads(line)
                reason = str(record.get("reason", "unknown"))
                reasons[reason] += 1
                doc_id = record.get("id")
                if isinstance(doc_id, str):
                    if doc_id in drops:
                        raise ValueError(f"duplicate decontam drop id {doc_id}")
                    drops[doc_id] = record
    return drops, reasons


def read_quality_rule_counts(path: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    pattern = re.compile(r"^\s+(q_[a-z_]+)\s+(\d+)\s*$")
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            match = pattern.match(line)
            if match:
                counts[match.group(1)] = int(match.group(2))
    return counts


def _temp_file(destination: Path) -> tuple[int, Path]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{destination.name}.partial-", dir=destination.parent)
    return fd, Path(name)


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object in {path}")
    return value


def _apply_exposure(summary: dict[str, Any], budget: int, replay_cap: float) -> None:
    sources = summary["per_source"]
    retro = sum(v.get("final_tokens", 0) for k, v in sources.items() if k in RETRO_SOURCES)
    nonretro = sum(v.get("final_tokens", 0) for k, v in sources.items() if k not in RETRO_SOURCES)
    retro_exposure = min(float(budget), replay_cap * retro)
    nonretro_exposure = max(0.0, budget - retro_exposure)
    for name, values in sources.items():
        tokens = values.get("final_tokens", 0)
        if name in RETRO_SOURCES:
            exposure = retro_exposure * tokens / retro if retro else 0.0
        else:
            exposure = nonretro_exposure * tokens / nonretro if nonretro else 0.0
        values[f"train_tokens_{budget}"] = int(round(exposure))
        values[f"mix_share_{budget}"] = exposure / budget if budget else 0.0
        values[f"epochs_{budget}"] = exposure / tokens if tokens else 0.0
    summary["training_budgets"][str(budget)] = {
        "retro_unique_tokens": retro,
        "retro_exposure_tokens": int(round(retro_exposure)),
        "retro_share": retro_exposure / budget if budget else 0.0,
        "retro_replay_factor": retro_exposure / retro if retro else 0.0,
        "nonretro_unique_tokens": nonretro,
        "nonretro_exposure_tokens": int(round(nonretro_exposure)),
        "total_unique_tokens": summary["totals"]["final_tokens"],
        "total_recommended_tokens": budget,
        "policy": "non-retro proportional to unique tokens; retro replay capped at the configured factor",
    }


def assemble(
    manifest_list: Path,
    exact_path: Path,
    near_path: Path,
    quality_path: Path,
    status_path: Path,
    fit_root: Path,
    exact_pairs_path: Path,
    quality_log: Path,
    run_summary_path: Path,
    decontam_manifest: Path,
    manifest_out: Path,
    summary_out: Path,
    pairs_out: Path,
    audit_out: Path,
    budgets: list[int],
    retro_replay_cap: float,
) -> dict[str, Any]:
    destinations = (manifest_out, summary_out, pairs_out, audit_out)
    if len(set(destinations)) != len(destinations):
        raise ValueError("output destinations must be distinct")
    existing = [str(path) for path in destinations if path.exists()]
    if existing:
        raise FileExistsError(f"refusing to overwrite outputs: {', '.join(existing)}")

    paths = [Path(line) for line in manifest_list.read_text(encoding="utf-8").splitlines() if line]
    if not paths or len(paths) != len(set(paths)):
        raise ValueError("manifest list is empty or contains duplicate paths")
    fit_root = fit_root.resolve()
    exact_records = _load_exact_by_doc_id(exact_path)
    decontam_drops, decontam_drop_reasons = read_decontam_drops(decontam_manifest)
    quality_rules = read_quality_rule_counts(quality_log)
    exact_pairs = _load_json(exact_pairs_path)
    run_summary = _load_json(run_summary_path)
    counters: defaultdict[str, Counter[str]] = defaultdict(Counter)
    near_drops_by_cluster: defaultdict[str, Counter[str]] = defaultdict(Counter)
    seen_decontam_ids: set[str] = set()
    decontam_answer_hits = 0
    totals: Counter[str] = Counter()

    manifest_fd, manifest_tmp = _temp_file(manifest_out)
    audit_fd, audit_tmp = _temp_file(audit_out)
    try:
        with os.fdopen(manifest_fd, "w", encoding="utf-8") as final_stream, \
             os.fdopen(audit_fd, "w", encoding="utf-8") as audit_stream, \
             near_path.open(encoding="utf-8") as near_stream, \
             quality_path.open(encoding="utf-8") as quality_stream, \
             status_path.open(encoding="utf-8") as status_stream:
            for manifest_path in paths:
                is_fit = manifest_path.resolve().is_relative_to(fit_root)
                with manifest_path.open(encoding="utf-8") as source_stream:
                    for line_no, line in enumerate(source_stream, 1):
                        if not line.strip():
                            continue
                        try:
                            row = json.loads(line)
                        except json.JSONDecodeError as exc:
                            raise ValueError(f"malformed source row at {manifest_path}:{line_no}") from exc
                        if not isinstance(row, dict):
                            raise ValueError(f"source row is not an object at {manifest_path}:{line_no}")
                        doc_id = row.get("doc_id")
                        source = row.get("source")
                        tok_count = row.get("tok_counts", {}).get(TOKENIZER_ID8)
                        if not isinstance(doc_id, str) or not isinstance(source, str):
                            raise ValueError(f"missing doc_id/source at {manifest_path}:{line_no}")
                        if not isinstance(tok_count, int) or tok_count < 0:
                            raise ValueError(f"missing D640 count at {manifest_path}:{line_no}")
                        exact = exact_records.pop(doc_id, None)
                        if exact is None:
                            raise ValueError(f"exact stage missing {doc_id} at {manifest_path}:{line_no}")
                        near = _record(near_stream, manifest_path, "near", line_no)
                        quality = _record(quality_stream, manifest_path, "quality", line_no)
                        status = _record(status_stream, manifest_path, "merged status", line_no)
                        for label, record in (("exact", exact), ("near", near),
                                              ("quality", quality), ("merged status", status)):
                            if record.get("doc_id") != doc_id:
                                raise ValueError(f"{label} id mismatch at {manifest_path}:{line_no}")
                        expected_keep = (exact.get("keep") is True and near.get("keep") is True
                                         and quality.get("keep") is True)
                        if status.get("keep") is not expected_keep:
                            raise ValueError(f"merged status mismatch at {manifest_path}:{line_no}")

                        source_counts = counters[source]
                        source_counts["input_docs"] += 1
                        source_counts["input_tokens"] += tok_count
                        totals["input_docs"] += 1
                        totals["input_tokens"] += tok_count
                        if is_fit:
                            source_counts["fit_candidate_docs"] += 1
                            source_counts["fit_candidate_tokens"] += tok_count
                            totals["fit_candidate_docs"] += 1
                            totals["fit_candidate_tokens"] += tok_count
                        if exact.get("keep") is True:
                            source_counts["exact_unique_docs"] += 1
                            source_counts["exact_unique_tokens"] += tok_count
                            totals["exact_unique_docs"] += 1
                            totals["exact_unique_tokens"] += tok_count
                        else:
                            source_counts["exact_dropped_docs"] += 1
                            source_counts["exact_dropped_tokens"] += tok_count
                            totals["exact_dropped_docs"] += 1
                            totals["exact_dropped_tokens"] += tok_count
                        if near.get("drop_reason") == "near_dup":
                            source_counts["near_dropped_docs"] += 1
                            source_counts["near_dropped_tokens"] += tok_count
                            totals["near_dropped_docs"] += 1
                            totals["near_dropped_tokens"] += tok_count
                            near_drops_by_cluster[near["dedup_cluster"]][source] += 1
                        if near.get("keep") is True:
                            source_counts["near_unique_docs"] += 1
                            source_counts["near_unique_tokens"] += tok_count
                            totals["near_unique_docs"] += 1
                            totals["near_unique_tokens"] += tok_count
                        if quality.get("keep") is False:
                            source_counts["quality_dropped_docs"] += 1
                            source_counts["quality_dropped_tokens"] += tok_count
                            totals["quality_dropped_docs"] += 1
                            totals["quality_dropped_tokens"] += tok_count
                            source_counts[f"{quality.get('drop_reason', 'q_unknown')}_docs"] += 1
                        if status.get("keep") is not True:
                            source_counts["global_dropped_docs"] += 1
                            source_counts["global_dropped_tokens"] += tok_count
                            totals["global_dropped_docs"] += 1
                            totals["global_dropped_tokens"] += tok_count
                        if is_fit and status.get("keep") is True:
                            source_counts["pre_decontam_docs"] += 1
                            source_counts["pre_decontam_tokens"] += tok_count
                            totals["pre_decontam_docs"] += 1
                            totals["pre_decontam_tokens"] += tok_count
                            drop = decontam_drops.get(doc_id)
                            if drop is not None:
                                seen_decontam_ids.add(doc_id)
                                reason = str(drop.get("reason", "unknown"))
                                source_counts["decontam_dropped_docs"] += 1
                                source_counts["decontam_dropped_tokens"] += tok_count
                                source_counts[f"decontam_{reason}_docs"] += 1
                                totals["decontam_dropped_docs"] += 1
                                totals["decontam_dropped_tokens"] += tok_count
                                if reason == "eval_13gram_exact":
                                    labels = drop.get("eval_labels", [])
                                    answer_hit = any("answer" in str(label).casefold() for label in labels)
                                    decontam_answer_hits += int(answer_hit)
                                    audit_stream.write(json.dumps({
                                        "doc_id": doc_id,
                                        "source": source,
                                        "reason": reason,
                                        "answer_side": answer_hit,
                                        "eval_labels": labels,
                                        "n_matching_windows": drop.get("n_matching_windows"),
                                        "first_token_pos": drop.get("first_token_pos"),
                                        "first_window_hash": drop.get("first_window_hash"),
                                        "n_eval_labels": drop.get("n_eval_labels"),
                                    }, ensure_ascii=False, separators=(",", ":")) + "\n")
                                continue
                            if not row.get("license") or not str(row.get("rights_note", "")).strip():
                                raise ValueError(f"fit row lacks rights provenance: {doc_id}")
                            row["dedup_cluster"] = status.get("dedup_cluster")
                            row["quality_score"] = status.get("quality_score")
                            row["d640_tokens"] = tok_count
                            row["decontam_status"] = "clear_exact_13gram"
                            final_stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                            source_counts["final_docs"] += 1
                            source_counts["final_tokens"] += tok_count
                            totals["final_docs"] += 1
                            totals["final_tokens"] += tok_count
                        elif is_fit:
                            source_counts["pre_decontam_dropped_docs"] += 1
                            source_counts["pre_decontam_dropped_tokens"] += tok_count
                            totals["pre_decontam_dropped_docs"] += 1
                            totals["pre_decontam_dropped_tokens"] += tok_count
            for stream, label in ((near_stream, "near"), (quality_stream, "quality"),
                                  (status_stream, "merged status")):
                _check_eof(stream, label)
            if exact_records:
                raise ValueError(f"exact stage contains {len(exact_records)} unmatched records")
        missing_hits = set(decontam_drops) - seen_decontam_ids
        if missing_hits:
            sample = sorted(missing_hits)[:3]
            raise ValueError(f"decontam drops not found in pre-decontam fit set: {sample}")

        keeper_sources: dict[str, str] = {}
        wanted_clusters = set(near_drops_by_cluster)
        if wanted_clusters:
            with near_path.open(encoding="utf-8") as near_stream:
                for manifest_path in paths:
                    with manifest_path.open(encoding="utf-8") as source_stream:
                        for line_no, line in enumerate(source_stream, 1):
                            if not line.strip():
                                continue
                            row = json.loads(line)
                            near = _record(near_stream, manifest_path, "near pair join", line_no)
                            if near.get("doc_id") != row.get("doc_id"):
                                raise ValueError(f"near pair join id mismatch at {manifest_path}:{line_no}")
                            cluster = near.get("dedup_cluster")
                            if cluster in wanted_clusters and near.get("keep") is True:
                                doc_id = row["doc_id"]
                                if not cluster.startswith("n") or doc_id[:12] != cluster[1:]:
                                    raise ValueError(f"near cluster representative mismatch: {cluster} / {doc_id}")
                                source = row["source"]
                                prior = keeper_sources.setdefault(cluster, source)
                                if prior != source:
                                    raise ValueError(f"near cluster keeper source collision: {cluster}")
                _check_eof(near_stream, "near pair join")
        if set(keeper_sources) != wanted_clusters:
            raise ValueError(f"near keeper mapping incomplete: {len(wanted_clusters - set(keeper_sources))} clusters")
        near_pairs: Counter[str] = Counter()
        for cluster, removed_sources in near_drops_by_cluster.items():
            keeper = keeper_sources[cluster]
            for removed_source, count in removed_sources.items():
                near_pairs[f"{removed_source} -> {keeper}"] += count

        per_source: dict[str, dict[str, Any]] = {}
        for source, values in sorted(counters.items()):
            per_source[source] = dict(values)
            per_source[source]["mix_share"] = (
                values["final_tokens"] / totals["final_tokens"] if totals["final_tokens"] else 0.0
            )
        summary: dict[str, Any] = {
            "schema": "t64-corpus-final-v1",
            "tokenizer": {"id8": TOKENIZER_ID8, "sha256": TOKENIZER_SHA256},
            "manifest_count": len(paths),
            "manifest_paths_sha256": run_summary.get("manifest_sha256"),
            "quality_thresholds": QUALITY_THRESHOLDS,
            "quality_rule_drop_counts_overlapping": quality_rules,
            "quality_drop_reasons_primary": {
                source: {key.removesuffix("_docs"): value for key, value in values.items()
                         if key.startswith("q_") and key.endswith("_docs")}
                for source, values in per_source.items()
            },
            "dedup_removed_by_source_pair": {
                "exact": exact_pairs.get("removed_by_source_pair", {}),
                "near": dict(sorted(near_pairs.items())),
            },
            "decontam": {
                "manifest": str(decontam_manifest),
                "drop_reasons": dict(sorted(decontam_drop_reasons.items())),
                "exact_overlap_docs": sum(1 for value in decontam_drops.values()
                                           if value.get("reason") == "eval_13gram_exact"),
                "answer_side_hit_docs": decontam_answer_hits,
                "audit_hits": str(audit_out),
            },
            "stage_wall_seconds": run_summary.get("stages", {}),
            "totals": dict(totals),
            "per_source": per_source,
            "training_budgets": {},
            "retro_replay_cap": retro_replay_cap,
            "retro_sources": sorted(RETRO_SOURCES),
        }
        for budget in budgets:
            _apply_exposure(summary, budget, retro_replay_cap)
        pair_record = {
            "exact_removed_by_source_pair": exact_pairs.get("removed_by_source_pair", {}),
            "near_removed_by_source_pair": dict(sorted(near_pairs.items())),
        }
        fd, summary_tmp = _temp_file(summary_out)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(summary, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
        fd, pairs_tmp = _temp_file(pairs_out)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(pair_record, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
        os.replace(manifest_tmp, manifest_out)
        os.replace(audit_tmp, audit_out)
        os.replace(pairs_tmp, pairs_out)
        os.replace(summary_tmp, summary_out)
        return summary
    except BaseException:
        # Keep partial files for inspection; never erase a potentially useful build artifact.
        raise


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest-list", type=Path, required=True)
    ap.add_argument("--exact", type=Path, required=True)
    ap.add_argument("--near", type=Path, required=True)
    ap.add_argument("--quality", type=Path, required=True)
    ap.add_argument("--status", type=Path, required=True)
    ap.add_argument("--fit-root", type=Path, required=True)
    ap.add_argument("--exact-pairs", type=Path, required=True)
    ap.add_argument("--quality-log", type=Path, required=True)
    ap.add_argument("--run-summary", type=Path, required=True)
    ap.add_argument("--decontam-manifest", type=Path, required=True)
    ap.add_argument("--manifest-out", type=Path, required=True)
    ap.add_argument("--summary-out", type=Path, required=True)
    ap.add_argument("--pairs-out", type=Path, required=True)
    ap.add_argument("--audit-out", type=Path, required=True)
    ap.add_argument("--budget", type=int, action="append", default=[])
    ap.add_argument("--retro-replay-cap", type=float, default=4.0)
    args = ap.parse_args(argv)
    if args.retro_replay_cap < 0 or any(value <= 0 for value in args.budget):
        ap.error("budgets must be positive and the retro replay cap nonnegative")
    try:
        result = assemble(
            args.manifest_list, args.exact, args.near, args.quality, args.status,
            args.fit_root, args.exact_pairs, args.quality_log, args.run_summary,
            args.decontam_manifest, args.manifest_out, args.summary_out,
            args.pairs_out, args.audit_out, args.budget, args.retro_replay_cap,
        )
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        print(f"assemble_final_manifest: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"manifest": str(args.manifest_out), "summary": str(args.summary_out),
                      "final_docs": result["totals"].get("final_docs", 0),
                      "final_tokens": result["totals"].get("final_tokens", 0)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
